#pragma once
namespace planet::ocean {
// Included in the submerged HDR resolve, after the opaque depth and water
// volume are available. Coordinates inside a jet are metres from its orifice.
inline constexpr char ventVolumeGLSL[] = R"GLSL(
layout(binding=4) uniform sampler3D shapeNoise;
uniform int smokerCount;
uniform vec4 smokerMouth[12];
uniform float ventClock;
const mat3 jetTurn=mat3(.00,.80,.60,-.80,.36,-.48,-.60,-.48,.64);
float jetDensity(vec3 p,vec3 seed) {
  float z=max(0.,p.y), spread=.18+.132*z;
  // Invert the widening jet before advancing parcels. A parcel retains
  // its shape as it rises; its temporal frequency is independent of height.
  vec3 flow=vec3(p.x, z-ventClock*.94, p.z);
  // Curl of a scalar stream function in the horizontal plane. The second
  // rotated octave rolls the entrained water into smaller lateral eddies.
  vec3 q=flow*.043+seed;
  float n=textureLod(shapeNoise,q,0.).r;
  vec2 curl=vec2(textureLod(shapeNoise,q+vec3(0,0,.017),0.).r-n,
                 n-textureLod(shapeNoise,q+vec3(.017,0,0),0.).r);
  vec3 parcel=vec3(p.x, 5.6*log(1.+z/5.6), p.z)/vec3(1.+.12*z,1.,1.+.12*z);
  parcel.y-=ventClock*.83;
  vec3 warped=jetTurn*parcel*.126+seed;
  vec4 billows=textureLod(shapeNoise,warped+vec3(curl.x,.0,curl.y)*.70,0.);
  vec4 edge=textureLod(shapeNoise,jetTurn*warped*2.24+.31*billows.gba,0.);
  // Coherent packets of varying buoyancy entrain water between heads.
  // Anchor lateral curl smoothly above the orifice so plumes never detach at low height.
  vec3 head=textureLod(shapeNoise,seed+vec3(.03*p.x,.135*flow.y,.03*p.z),0.).rgb;
  spread*=.76+.68*head.g;
  float lift=smoothstep(.0,3.2,z);
  vec2 axis=p.xz/spread-lift*(2.35*curl+(billows.rb-.5)*.72+(head.rb-.5)*.62);
  float baseAnchor=.64*(1.-smoothstep(.0,3.6,z));
  float shell=1.18+baseAnchor-length(axis)+1.68*(billows.g-.43)+.96*(edge.g-.45)+.40*(edge.b-.46);
  return smoothstep(-.10,.38,shell)*(1.70+2.40*billows.g)*(1.-smoothstep(6.8,10.8,z));
}
// Intersect a finite jet bound, then narrow it to the local plume radius.
// Clip against the first opaque surface before sampling density or refraction.
bool jetSpan(vec3 ro,vec3 rd,float limit,out float enter,out float leave) {
  float a=dot(rd.xz,rd.xz), b=dot(ro.xz,rd.xz), c=dot(ro.xz,ro.xz)-5.2*5.2;
  float disc=b*b-a*c;
  if(disc<0.) return false;
  enter=0.; leave=limit;
  if(a>.00001) {
    float h=sqrt(disc);
    enter=max(enter,(-b-h)/a); leave=min(leave,(-b+h)/a);
  } else if(c>0.) return false;
  if(abs(rd.y)>.00001){
    vec2 ends=(vec2(0.,11.2)-ro.y)/rd.y;
    enter=max(enter,min(ends.x,ends.y)); leave=min(leave,max(ends.x,ends.y));
  } else if(ro.y<0. || ro.y>11.2) return false;
  return leave>enter;
}
vec4 ventColumns(vec3 ray,vec3 up,float limit,sampler3D fog,vec2 uv,out vec2 refraction,out float heatDistance,out float smokeDistance,float jitter) {
  vec3 east=normalize(cross(abs(up.z)<.9?vec3(0,0,1):vec3(0,1,0),up));
  mat3 intoJet=transpose(mat3(east,up,cross(up,east)));
  vec3 rd=intoJet*ray;
  vec4 composite=vec4(0,0,0,1);
  refraction=vec2(0); heatDistance=limit; smokeDistance=limit;
  for(int i=0;i<smokerCount;++i){
    vec3 ro=-intoJet*smokerMouth[i].xyz;
    float start,end;
    if(!jetSpan(ro,rd,limit,start,end)) continue;
    float closest=clamp(-dot(rd.xz,ro.xz)/max(.00001,dot(rd.xz,rd.xz)),start,end);
    vec3 nearest=ro+rd*closest;
    float maxHeight=max(ro.y+start*rd.y,ro.y+end*rd.y);
    if(length(nearest.xz)>2.25*(.18+.132*maxHeight)) continue;
    // A world-space seed keeps the field stable when another vent becomes
    // the nearest. Integer-metre site identity travels with the vent.
    vec3 seed=fract(smokerMouth[i].w*vec3(19.31,41.73,73.19));
    float heat=smoothstep(.2,.48,nearest.y)*(1.-smoothstep(2.8,4.5,nearest.y))*
               (1.-smoothstep(.13,.48+.12*nearest.y,length(nearest.xz)));
    if(heat>0.){
      vec3 q=(nearest-vec3(0,ventClock*1.6,0))*.64+seed;
      vec2 slope=textureLod(shapeNoise,q,0.).rg-textureLod(shapeNoise,q+vec3(.021),0.).rg;
      refraction+=heat*vec2(slope.y,-slope.x)*.012/max(1.,.055*closest);
      heatDistance=min(heatDistance,closest);
    }
    // A hot lens bends light from subsequent samples as well as the
    // opaque colour behind it. Convert screen displacement to jet metres.
    vec3 bend=intoJet*(rightVec*refraction.x+upVec*refraction.y)*2.*dot(ray,forwardDir);
    float stepM=clamp((end-start)/52.,.06,.28);
    vec3 emission=vec3(0); float trans=1.;
    for(int k=0;k<96 && start+(float(k)+jitter)*stepM<end && trans>.015;++k){
      float distanceM=start+(float(k)+jitter)*stepM;
      vec3 pos=ro+rd*distanceM+bend*max(0.,distanceM-heatDistance);
      float z=pos.y, w=.18+.132*z;
      if(length(pos.xz)>2.25*w) continue;
      float density=jetDensity(pos,seed);
      if(density<.012) continue;
      vec3 sampleWorld=ray*distanceM;
      vec3 rim=vec3(.0006,.0008,.0011);
      // Directional overhang & billow-ridge occlusion sculpts rich 3D charcoal cauliflower folds.
      float lobeWidth=.28+.078*z;
      float overhang=jetDensity(pos+vec3(-.58,.74,.22)*lobeWidth,seed);
      float undercut=exp(-2.35*overhang);
      float ridge=clamp(.12+1.18*undercut,0.,1.42);
      for(int arm=0;arm<2;++arm){
        vec3 L;
        float irradiance=spotBeam(arm,sampleWorld,L);
        // Sculpted ROV floodlight sheen catches outer rounded cauliflower billows
        // cleanly while deep crevices and upper abyss plumes stay dense volcanic soot.
        float distanceToArm=length(lampOrigin[arm]-sampleWorld);
        float heightMask=smoothstep(.35,2.4,z)*(1.-smoothstep(5.6,9.8,z));
        float bounce=abyssLamp*.092*exp(-.042*distanceToArm)*heightMask*(.12+.88*undercut*undercut);
        vec3 towardArm=intoJet*L;
        float travel=min(.72,w)*.80;
        float blocker=jetDensity(pos+towardArm*travel,seed);
        float selfShadow=exp(-3.0*travel*blocker);
        rim+=vec3(.40,.46,.52)*(irradiance*1.10+bounce)*(.06+.94*selfShadow);
      }
      rim*=ridge;
      // Vivid 2200 K molten-amber fire glows strictly inside the tight chimney throat
      // and licks into the underside crevices of the lowest soot billows while the
      // towering cauliflower column above stays dense sculpted dark volcanic soot.
      float toThroat=length(pos*vec3(1.52,1.08,1.52));
      float below=jetDensity(pos-vec3(0.,min(.56,.18+.14*z),0.),seed);
      float underLit=exp(-2.15*below*min(z,2.1));
      float coreFlame=exp(-2.95*toThroat)*(1.-smoothstep(.0,1.25,z))*(.18+.82*underLit);
      float billowEmber=exp(-1.02*toThroat)*(1.-smoothstep(.10,3.6,z))*underLit*exp(-1.60*overhang);
      vec3 source=rim+vec3(10.5,2.45,.12)*coreFlame+vec3(6.8,1.45,.07)*billowEmber;
      float alpha=1.-exp(-density*stepM*4.35);
      emission+=trans*alpha*source; trans*=1.-alpha;
    }
    if(trans<.985) smokeDistance=min(smokeDistance,start);
    // Extinction removes only light behind the jet. Keep only restrained foreground
    // water scattering so dense soot plumes never wash into pale grey clouds.
    float slice=clamp(log2(max(.25,start)*4.)*.1,0.,1.);
    vec3 foreground=textureLod(fog,vec3(uv,(.5+63.*slice)/64.),0.).rgb;
    composite.rgb+=composite.a*(emission*exp(-.028*closest)+(1.-trans)*foreground*.24);
    composite.a*=trans;
  }
  return composite;
}
)GLSL";
} // namespace planet::ocean
