#pragma once

namespace material_texture {
// A patch lives at each vertex of a staggered triangular lattice. Both triangles
// incident on an edge use the same two stamps there. A compact, smooth
// hexagonal kernel keeps the surviving stamps' slopes continuous as well.
inline constexpr char stochasticGLSL[] = R"GLSL(
struct Stamp { vec2 local, offset, axis; };
struct Stamps { Stamp s[3]; vec3 w; };
uint stampHash(uvec2 cell) {
  uint h = cell.x * 1597334677u ^ cell.y * 3812015801u;
  h ^= h >> 16; h *= 2246822519u; return h ^ (h >> 13);
}
// Smoothed lattice value and its two analytic partial derivatives.
float growthVal(vec2 p) {
  ivec2 cell=ivec2(floor(p));
  vec2 f=fract(p), w=f*f*(3.-2.*f);
  vec4 h=vec4(stampHash(uvec2(cell)),stampHash(uvec2(cell+ivec2(1,0))),
              stampHash(uvec2(cell+ivec2(0,1))),stampHash(uvec2(cell+ivec2(1,1))))*(1./4294967296.);
  return mix(mix(h.x,h.y,w.x),mix(h.z,h.w,w.x),w.y);
}
vec3 growthField(vec2 p) {
  ivec2 cell=ivec2(floor(p));
  vec2 f=fract(p), w=f*f*(3.-2.*f);
  vec4 h=vec4(stampHash(uvec2(cell)),stampHash(uvec2(cell+ivec2(1,0))),
              stampHash(uvec2(cell+ivec2(0,1))),stampHash(uvec2(cell+ivec2(1,1))))*(1./4294967296.);
  return vec3(mix(mix(h.x,h.y,w.x),mix(h.z,h.w,w.x),w.y),
              6.*f*(1.-f)*mix(h.yz-h.xx,h.ww-h.zy,w.yx));
}
vec2 stampTurn(vec2 axis, vec2 v) {
  return vec2(axis.x*v.x-axis.y*v.y, dot(axis.yx,v));
}
Stamp makeStamp(ivec2 id, vec2 fromVertex) {
  uint h = stampHash(uvec2(id));
  float angle = float(h >> 22) * (6.2831853 / 1024.);
  vec2 axis = vec2(cos(angle),sin(angle));
  vec2 offset = vec2(h & 2047u, (h >> 11) & 2047u) / 2048.;
  return Stamp(stampTurn(axis,fromVertex), offset, axis);
}
// Split the world origin before adding the local fraction. Even against the
// ground a millimetre of camera motion must survive planetary coordinates.
vec2 stampGrid(vec2 p) { return vec2(p.x - .5*p.y, p.y); }
float hexWeight(vec2 d) {
  vec3 a = 1.-smoothstep(vec3(0),vec3(1),abs(vec3(d,d.x+d.y)));
  return a.x*a.y*a.z;
}
Stamps materialStamps(vec2 uv, vec2 origin) {
  vec2 base = stampGrid(origin), grid = stampGrid(uv) + fract(base);
  ivec2 cell = ivec2(floor(base)) + ivec2(floor(grid));
  vec2 f = fract(grid), p = vec2(f.x + .5*f.y, f.y);
  bool lower = f.x + f.y < 1.;
  ivec2 corner = lower ? ivec2(0) : ivec2(1);
  Stamps t;
  t.s[0] = makeStamp(cell+corner, p-float(corner.x)*vec2(1.5,1));
  t.s[1] = makeStamp(cell+ivec2(1,0), p-vec2(1,0));
  t.s[2] = makeStamp(cell+ivec2(0,1), p-vec2(.5,1));
  vec3 w=vec3(hexWeight(f-vec2(corner)),hexWeight(f-vec2(1,0)),hexWeight(f-vec2(0,1)));
  t.w = w / dot(w,vec3(1));
  return t;
}
// Decode each slope in the destination tangent frame before blending.
// The last mip supplies the scan's actual mean for variance restoration.
vec4 stampValue(vec4 v, vec2 axis, bool normalMap) {
  if(normalMap) v.xy = .5 + stampTurn(vec2(axis.x,-axis.y),v.xy-.5);
  return v;
}
vec4 stampContrast(vec4 sum, vec4 mean, vec3 w) {
  return clamp(mean + (sum-mean)*inversesqrt(dot(w,w)),0.,1.);
}
vec4 stampGrad(sampler2D tex, Stamps t, vec2 dx, vec2 dy, bool normalMap) {
  vec4 sum = vec4(0);
  for(int i=0;i<3;++i) {
    if(t.w[i]<=1e-4) continue;
    Stamp s=t.s[i];
    vec4 v=textureGrad(tex,s.local+s.offset,stampTurn(s.axis,dx),stampTurn(s.axis,dy));
    sum += t.w[i]*stampValue(v,s.axis,normalMap);
  }
  vec4 mean=textureLod(tex,vec2(.5),16.);
  if(normalMap) mean.xy=vec2(.5);
  return stampContrast(sum,mean,t.w);
}
#ifndef VISBUF_COMPUTE
vec4 localScan(sampler2D tex, vec2 uv, bool normalMap) {
  return stampGrad(tex,materialStamps(uv,vec2(0)),dFdx(uv),dFdy(uv),normalMap);
}
#endif
)GLSL";
} // namespace material_texture
