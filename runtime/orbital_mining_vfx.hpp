#pragma once
#include "orbital_mining_thermal.hpp"

namespace planet::mining {
inline constexpr char screenVertex[] = R"(#version 460 core
out vec2 ndc;
void main(){ndc=vec2((gl_VertexID<<1)&2,gl_VertexID&2)*2.-1.;gl_Position=vec4(ndc,0,1);}
)";
inline const std::string beamFragment =
    std::string("#version 460 core\n") + orbitalThermalGLSL + R"GLSL(
in vec2 ndc;out vec4 color;
layout(binding=0) uniform sampler2D depthMap;
uniform vec3 impact,source,forward,right,up;
uniform vec2 jitter;
uniform float nearZ,time,beam,pilot,toolRadius,afterglow;
uniform int waves;
uniform vec4 fronts[16]; // eye-relative centre and current radius
float square(float x){return x*x;}
void main(){
  vec3 ray=forward+right*(ndc.x-jitter.x)+up*(ndc.y-jitter.y);
  float depth=texelFetch(depthMap,ivec2(gl_FragCoord.xy),0).r;
  float z=nearZ/max(depth,1e-8);
  vec3 rel=ray*z, dx=dFdx(rel),dy=dFdy(rel);
  vec3 rd=normalize(ray), axis=normalize(source-impact);
  float total=length(source-impact),farT=depth>0.?length(rel):1e7;
  float cs=dot(axis,rd),sn2=max(.00001,1.-cs*cs);
  // Cross the finite cylinder in ray metres. Clip both interval endpoints
  // against the cap planes and the opaque depth before integrating density.
  vec3 perp=rd-axis*cs, off=-impact+axis*dot(axis,impact);
  float t0=-dot(off,perp)/sn2, closest=length(off+perp*t0);
  float r=toolRadius*.10*(beam>0.?1.:.1);
  float maxR=26.*r+.5;
  float span=sqrt(max(0.,maxR*maxR-closest*closest)/sn2);
  float lo=max(0.,t0-span),hi=min(farT,t0+span);
  if(abs(cs)>.00001){
    float cap=dot(axis,impact)/cs,end=cap+total/cs;
    lo=max(lo,min(cap,end));hi=min(hi,max(cap,end));
  }
  vec3 col=vec3(0.),cyan=vec3(.18,.80,1.), gold=vec3(1.,.216,.032);
  if(closest<maxR && hi>lo && beam+pilot>0.){
    float mid=clamp(t0,lo,hi), h=clamp(dot(rd*mid-impact,axis),0.,total);
    float scale=r*(1.+1.6*h/total);
    vec3 d=rd*mid-impact-axis*h;
    float radial=length(d)/scale;
    vec3 u=normalize(cross(axis,abs(axis.z)<.9?vec3(0,0,1):vec3(0,1,0))),v=cross(axis,u);
    float diamonds=pow(.5+.5*cos(h/(scale*3.)+time*7.),4.);
    float w=.33+.16*diamonds;
    // Integral of radial Gaussian core along the unobscured ray interval.
    float fringe=max(.001,scale*w/sqrt(sn2));
    float fraction=.5*(tanh((hi-t0)/fringe)-tanh((lo-t0)/fringe));
    float core=exp(-square(closest/(scale*w)))*fraction;
    float flicker=.93+.07*sin(time*43.+h*.3);
    col+=core*mix(vec3(2.,5.,8.)*pilot,vec3(57.,82.,97.)*flicker,beam);
    col+=beam*cyan*(.9+3.*diamonds)*exp(-radial*2.)*fraction;
    // Project each physical helix onto the ray. Newton steps on the local
    // tangent keep its near and far sides connected in an oblique view.
    if(radial<4. && beam>0.)for(int strand=0;strand<2;++strand){
      float y=h, pitch=strand==0?.30:-.18, distanceToWire=10.*scale;
      for(int it=0;it<4;++it){
        float turn=pitch*y/scale+time*(strand==0?-5.:3.);
        vec3 ring=u*cos(turn)+v*sin(turn);
        vec3 wire=impact+axis*y+ring*scale*2.12;
        float t=clamp(dot(wire,rd),lo,hi);
        vec3 delta=wire-rd*t;
        vec3 tangent=axis+2.12*pitch*(-u*sin(turn)+v*cos(turn));
        tangent-=rd*dot(tangent,rd);
        distanceToWire=min(distanceToWire,length(delta));
        y=clamp(y-dot(delta,tangent)/max(dot(tangent,tangent),.025),0.,total);
      }
      float wireGlow=strand==0?1.:.45;
      col+=wireGlow*(vec3(.11,1.3,2.9)*exp(-square(distanceToWire/(scale*.165)))+
                     vec3(2.4,3.2,4.)*exp(-square(distanceToWire/(scale*.055)))+
                     vec3(.10,.20,.80)*.5*exp(-distanceToWire/(scale*.7)));
    }
    float stepM=(hi-lo)/12.;
    for(int i=0;i<12;++i){
      vec3 q=rd*(lo+(float(i)+.5)*stepM)-impact;
      float y=dot(q,axis);vec3 p=q-axis*y;
      float ripple=sin(y*.43+time*4.+1.7*sin(dot(p,u)*.6-y*.1))*.5+.5;
      float density=exp(-length(p)/(scale*(2.+.9*ripple)));
      col+=cyan*density*stepM/scale*(.007+.015*ripple)*(1.+cs*cs)*beam;
    }
  }
  if(beam>0.){
    // Aerosol forward scatter around the column. Its width is angular, as a
    // bright source seen through haze, so it holds its presence from orbit.
    float haze=max(r*9.,.0045*max(t0,1.));
    float hazeSpan=sqrt(max(0.,square(6.*haze)-closest*closest)/sn2);
    float hlo=max(0.,t0-hazeSpan),hhi=min(farT,t0+hazeSpan);
    if(abs(cs)>.00001){
      float cap=dot(axis,impact)/cs,end=cap+total/cs;
      hlo=max(hlo,min(cap,end));hhi=min(hhi,max(cap,end));
    }
    if(hhi>hlo && closest<6.*haze){
      float hazeFringe=max(.001,haze/sqrt(sn2));
      float along=.5*(tanh((hhi-t0)/hazeFringe)-tanh((hlo-t0)/hazeFringe));
      float g=.72,phase=(1.-g*g)/pow(1.+g*g-2.*g*abs(cs),1.5)*.08;
      col+=cyan*along*(.55*exp(-closest/haze)+.18*exp(-closest/(3.*haze)))*(.35+phase)*
           (.25+.75*smoothstep(150.,900.,t0));
    }
    // Where the column punches through the upper air it ionises thin shells.
    for(int k=0;k<2;++k){
      float lift=total*(k==0?.56:.74);
      vec3 centre=impact+axis*lift;
      float cosA=dot(rd,axis);
      if(abs(cosA)<1e-4)continue;
      float tk=dot(centre,axis)/cosA;
      if(tk<=0. || tk>farT)continue;
      float rho=length(rd*tk-centre);
      float pulse=fract(time*(k==0?.37:.29)+float(k)*.5);
      float R=toolRadius*(k==0?2.6:3.6)*(1.+.9*pulse),width=toolRadius*(.16+.22*pulse)+.0012*tk;
      float shell=exp(-square((rho-R)/width))+.25*exp(-square((rho-R*.62)/(1.6*width)));
      col+=vec3(.42,.58,1.65)*(1.-pulse)*(1.-pulse)*shell*min(5.,.6/abs(cosA))*(k==0?1.:.65);
    }
  }
  vec3 flare=impact+axis*(toolRadius*.25);
  float footT=clamp(dot(flare,rd),0.,farT);
  float glow=length(rd*footT-flare);
  // The impact corona widens with distance, as a fixed angle in the haze.
  float corona=glow/max(.0035*max(footT,1.),.9*toolRadius);
  col+=beam*(gold*2.8*exp(-glow/(.63*toolRadius))+
    vec3(5.5,3.2,1.)*exp(-square(glow/(toolRadius*.32)))+
    (vec3(1.,.42,.12)*1.6*exp(-corona)+vec3(.9,.55,.30)*.35*exp(-.25*corona))*
    (.2+.8*smoothstep(120.,900.,footT)));
  if(depth>0.){
    vec3 crossN=cross(dx,dy);
    vec3 n=(max(length(dx),length(dy))<max(.45,.012*z) && dot(crossN,crossN)>1e-12)?normalize(crossN):-rd;
    if(dot(n,rd)>0.)n=-n;
    vec3 q=rel-impact;
    float h=clamp(dot(q,axis),0.,total);
    vec3 toColumn=axis*h-q;
    float d=length(toColumn), df=length(q);
    // This pass cannot see albedo. Where soot or slag covers the ground,
    // scale the strike light by its reflectance against the native soil.
    float reflectance=thermalCount>0?mix(1.,.14,scarChar(rel)):1.;
    float lambert=(.28+.39*max(0.,dot(n,toColumn/max(d,.001))))*reflectance;
    col+=beam*cyan*.47*lambert/(1.+square(d/20.))*exp(-d/165.);
    vec3 toFoot=axis*6.-q;
    col+=gold*(beam*.95+.32*square(square(afterglow)))*reflectance*(.30+.54*max(0.,dot(n,normalize(toFoot))))/(1.+square(df/15.));
    float bounce=0.;
    for(int i=0;i<thermalCount;++i){
      Scar s=scars[i];vec3 v=s.b.xyz-s.a.xyz,start=rel-s.a.xyz;
      vec3 toScar=v*clamp(dot(start,v)/max(dot(v,v),.00001),0.,1.)-start;
      float distanceToScar=length(toScar);
      float facing=.21+.79*max(dot(n,toScar/max(distanceToScar,.001)),0.);
      // Radiated flux falls with the fourth power of absolute temperature.
      // This lets the river recover its sky reflection as the glass cools.
      float flux=square(square((293.+3507.*s.b.w)/3800.));
      bounce=max(bounce,flux*facing/(1.+square(distanceToScar/(1.5*s.a.w))));
    }
    col+=gold*bounce*.8;
    for(int i=0;i<waves;++i){
      vec3 diff=rel-fronts[i].xyz;
      float dist=length(diff-axis*dot(diff,axis));
      float rim=exp(-square((dist-fronts[i].w)/(.45+fronts[i].w*.018)));
      col+=vec3(.64,.47,.24)*rim*exp(-fronts[i].w*.032-abs(dot(diff,axis))*.08);
    }
    if(pilot>0.){
      float dist=length(q-axis*dot(q,axis));
      col+=vec3(.1,.9,1.4)*pilot*exp(-abs(dist-toolRadius)*5.);
    }
  }
  color=vec4(col,0);
}
)GLSL";

inline constexpr char particleVertex[] = R"GLSL(#version 460 core
struct Sprite {vec4 position, motion, state;};
layout(std430,binding=11) readonly buffer Sprites {Sprite sprites[];};
uniform mat4 vp;
uniform vec3 right,up,forward;
uniform int offset;
out vec2 uv,ribbon;flat out vec4 state;flat out float seed,span;out float viewZ;
void main(){
  vec2 corners[4]=vec2[](vec2(-1,-1),vec2(1,-1),vec2(-1,1),vec2(1,1));
  Sprite s=sprites[gl_InstanceID+offset];uv=corners[gl_VertexID];state=s.state;seed=s.motion.w;
  vec3 p=s.position.xyz;float size=s.position.w;
  vec3 longAxis=up,shortAxis=right;float stretch=1.;span=0.;
  if(state.x==1. && state.w>1.5)stretch=1.45;
  if(state.x!=1.){
    vec3 vel=s.motion.xyz-forward*dot(forward,s.motion.xyz);
    if(length(vel)>.001){longAxis=normalize(vel);shortAxis=normalize(cross(longAxis,forward));}
    // An arc segment is a camera-facing capsule: its rounded caps overlap the
    // neighbouring segments so a jagged bolt stays one continuous ribbon.
    span=state.x==3.?length(vel)*.5/max(size,.001):0.;
    stretch=state.x==3.?span+1.:1.+min(18.,length(vel)*.011/max(size,.001));
  }
  ribbon=vec2(uv.x,uv.y*stretch);
  p+=size*(shortAxis*uv.x+longAxis*uv.y*stretch);
  viewZ=dot(p,forward);gl_Position=vp*vec4(p,1);
}
)GLSL";
inline constexpr char particleFragment[] = R"GLSL(#version 460 core
in vec2 uv,ribbon;flat in vec4 state;flat in float seed,span;in float viewZ;out vec4 color;
uniform vec3 sunInView;
uniform float nearZ;
layout(binding=0) uniform sampler2D depthMap;
float hash3(vec3 p){
  p=fract(p*vec3(.1031,.11369,.13787));p+=dot(p,p.yxz+19.19);return fract((p.x+p.y)*p.z);
}
float cloudNoise(vec3 p){
  vec3 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);
  vec2 o=vec2(0,1);
  return mix(mix(mix(hash3(i),hash3(i+o.yxx),f.x),mix(hash3(i+o.xyx),hash3(i+o.yyx),f.x),f.y),
             mix(mix(hash3(i+o.xxy),hash3(i+o.yxy),f.x),mix(hash3(i+o.xyy),hash3(i+o.yyy),f.x),f.y),f.z);
}
float billows(vec3 p){
  mat3 turn=mat3(.8,0,.6,-.36,.8,.48,-.48,-.6,.64);
  float sum=0.,a=.55;
  for(int i=0;i<4;++i){sum+=a*cloudNoise(p);p=turn*p*2.08+2.9;a*=.5;}
  return sum;
}
void main(){
  float depth=texelFetch(depthMap,ivec2(gl_FragCoord.xy),0).r;
  float delta=nearZ/max(depth,1e-9)-viewZ;
  if(delta<=0.)discard;
  float age=state.y, life=state.z, wet=state.w;
  float t=age/life, fade=1.-smoothstep(.55,1.,t);
  if(state.x==1.){
    vec2 u=uv;float sphere=1.-dot(u,u);
    if(sphere<0.)discard;
    // Wet above one marks a hydrothermal wisp: thinner, torn by turbulence.
    float wisp=step(1.5,wet);wet=min(wet,1.);
    vec3 p=vec3(u*(2.7+.85*t),seed+age*.16);
    float n=billows(p+vec3(.35*cloudNoise(p*1.4),-age*.13,0));
    float density=mix(sphere+1.45*(n-.64),.75*sphere+2.1*(n-.58),wisp);
    float opacity=smoothstep(.045,.67,density)*smoothstep(0.,.24,sphere)*smoothstep(.012,.22,age)*fade*mix(1.,.34,wisp);
    float relief=clamp(.44+2.35*(n-.46)+.32*dot(vec3(u,sqrt(sphere)),sunInView),0.,1.);
    float rim=pow(1.-max(sphere,0.),2.)*max(0.,dot(u,sunInView.xy));
    vec3 ash=mix(vec3(.016,.016,.018),vec3(.21,.20,.19),relief)+rim*vec3(.26,.19,.12);
    vec3 steam=mix(vec3(.085,.125,.15),vec3(.62,.75,.79),relief);
    vec3 light=mix(ash,steam,wet)+vec3(1.1,.125,.013)*exp(-age*1.35)*(.16+.62*n)*(.7-.3*u.y)
         +vec3(.024,.083,.13)*exp(-age*1.1)*(.4+.6*relief);
    color=vec4(light,opacity*.48*smoothstep(0.,2.4,delta));
  } else if(state.x==3.){
    // Plasma arc. The outer layer is a wide cyan-violet sheath of ionised
    // air; the inner layer a white-hot channel with a thin blue fringe.
    float d=length(vec2(ribbon.x,max(abs(ribbon.y)-span,0.)));
    if(d>1.)discard;
    float edge=1.-smoothstep(.55,1.,d);
    vec3 light=wet>.5?
      (vec3(.22,.62,2.1)*exp(-3.2*d*d)+vec3(.30,.22,.95)*exp(-1.1*d*d))*edge:
      (vec3(10.,12.5,15.)*exp(-9.*d*d)+vec3(.9,2.6,6.4)*exp(-2.2*d*d))*edge;
    color=vec4(light*life,1.);
  } else {
    float d=length(uv);
    if(d>1.)discard;
    float hot=clamp(1.-t,0.,1.);
    vec3 glow=mix(vec3(.69,.062,.008),vec3(8.,3.5,.68),pow(hot,2.4));
    float core=exp(-d*d*4.);
    if(state.x==0. && fract(seed*.17)>.72){
      vec3 p=vec3(uv*2.6,seed);
      float crust=smoothstep(.39,.61,cloudNoise(p)*.7+.3*cloudNoise(p*2.21));
      glow=mix(glow,vec3(.12,.047,.025)*(1.+dot(uv,sunInView.xy)*.7),crust*(.8+.2*t));
    }
    color=vec4(glow*core+vec3(.7,.55,.32)*pow(core,7.)*hot,fade*(1.-smoothstep(.5,1.,d)));
  }
}
)GLSL";

class Renderer {
  struct Plate {
    V3 p, n, material;
  };
  struct Sprite {
    V3 p;
    float size;
    V3 v;
    float seed, kind, age, life, wet;
  };
  static_assert(sizeof(Sprite) == 48);
  Program rig{R"(#version 460 core
layout(location=0) in vec3 p;layout(location=1) in vec3 norm;layout(location=2) in vec3 material;
uniform mat4 vp;uniform vec3 origin,east,up,north;
out vec3 n,mat,eye;void main(){mat3 basis=mat3(east,up,north);n=basis*norm;mat=material;
eye=origin+basis*p;gl_Position=vp*vec4(eye,1.);})",
              R"(#version 460 core
in vec3 n,mat,eye;uniform vec3 sun;layout(location=0) out vec4 color;
layout(location=2) out vec4 materialAlbedo;
void main(){materialAlbedo=vec4(0);vec3 N=normalize(n),V=normalize(-eye);
float diffuse=max(dot(N,sun),0.),spec=pow(max(dot(normalize(V+sun),N),0.),36.);
color=vec4(mat*(.28+diffuse*1.65)+spec*.65+mat*max(0.,max(mat.r,mat.b)-1.),1.);})"};
  Program beamShader{screenVertex, beamFragment.c_str()},
      spriteShader{particleVertex, particleFragment};
  GLuint vao = 0, geometry = 0, sprites = 0;
  GLsizei vertices = 0;
  std::vector<Sprite> batch;

  void buildRig() {
    std::vector<Plate> mesh;
    // Rectangular-section girders share vertices only within each flat face.
    auto girder = [&](V3 a, V3 b, float width, float thick, V3 mat) {
      V3 axis = unit(b - a),
         right = unit(cross(axis, std::abs(axis.y) < .91f ? V3{0, 1, 0}
                                                          : V3{1, 0, 0})) *
                 width;
      V3 up = unit(cross(axis, right)) * thick;
      V3 pts[8];
      for (int i = 0; i < 8; ++i)
        pts[i] = (i & 4 ? b : a) + right * (i & 1 ? 1.f : -1.f) +
                 up * (i & 2 ? 1.f : -1.f);
      const int faces[][4] = {{0, 2, 3, 1}, {4, 5, 7, 6}, {0, 1, 5, 4},
                              {2, 6, 7, 3}, {0, 4, 6, 2}, {1, 3, 7, 5}};
      for (auto &f : faces) {
        V3 n = unit(cross(pts[f[1]] - pts[f[0]], pts[f[2]] - pts[f[0]]));
        for (int j : {0, 1, 2, 0, 2, 3})
          mesh.push_back({pts[f[j]], n, mat});
      }
    };
    auto polar = [](float r, float y, float a) {
      return V3{r * std::cos(a), y, r * std::sin(a)};
    };
    V3 hull{.15f, .166f, .174f}, ceramic{.48f, .47f, .414f},
        gold{2.3f, .68f, .12f}, ion{.18f, 2.4f, 3.5f};
    for (int i = 0; i < 48; ++i) {
      float a = float(i * 2 * pi / 48), b = float((i + 1) * 2 * pi / 48);
      // Segmented mirror cassettes, armoured housings and recessed bus bars.
      if (i % 6 != 5) {
        girder(polar(96, 6, a + .005f), polar(96, 6, b - .005f), 8, 2, ceramic);
        girder(polar(109, 2, a + .007f), polar(109, 2, b - .007f), 4, 6, hull);
        girder(polar(110, 8, a + .017f), polar(110, 8, b - .017f), 2, .7f,
               ceramic);
        girder(polar(91, 5, a + .02f), polar(91, 5, b - .02f), 2, 1, gold);
      }
      girder(polar(104, 0, a), polar(104, 0, b), 4, 4, hull);
      girder(polar(102, 13, a), polar(102, 13, b), 2, 2, ceramic);
      girder(polar(104, 1, a), polar(102, 13, b), 1, 1, hull);
      girder(polar(97, -1, a + .014f), polar(97, -1, b - .014f), 1.3f, 2, gold);
      girder(polar(30, -28, a), polar(30, -28, b), 3, 2, ceramic);
      girder(polar(27, -31, a), polar(27, -31, b), 1, 1, ion);
      if (i % 6 == 0) {
        for (int j = 0; j < 4; ++j) {
          float h = -43.f + j * 5;
          girder(polar(19 + j, h, a), polar(19 + j, h, a + float(pi * .25)), 3,
                 1.5f, j % 2 ? ion : hull);
        }
        girder(polar(104, 9, a), polar(27, -28, a + .18f), 2, 2, hull);
        girder(polar(105, 7, b), polar(27, -28, a + .18f), 1.4f, 1.4f, ceramic);
        girder(polar(84, 5, a), polar(35, -20, a + .14f), 2, .7f, gold);
        girder(polar(107, 8, a), polar(141, 26, a), 5, 4, hull);
        for (int fin = 0; fin < 9; ++fin) {
          float radius = 110.f + 3.5f * fin;
          girder(polar(radius, 11.f + 1.4f * fin, a - .08f),
                 polar(radius, 11.f + 1.4f * fin, a + .10f), 1, 1.8f, ceramic);
        }
        girder(polar(102, 15, a), polar(85, 41, a), 2, 2, ceramic);
        girder(polar(85, 41, a), polar(22, 12, a), 1, 2, hull);
        girder(polar(29, -28, a), polar(4, -44, a), 1, 1.5f, ion);
      }
    }
    girder({0, -44, 0}, {0, 18, 0}, 6, 6, hull);
    girder({0, -47, 0}, {0, -44, 0}, 6, 6, ion);
    vertices = GLsizei(mesh.size());
    glCreateVertexArrays(1, &vao);
    glCreateBuffers(1, &geometry);
    glCreateBuffers(1, &sprites);
    glNamedBufferData(geometry, GLsizeiptr(mesh.size() * sizeof(Plate)),
                      mesh.data(), GL_STATIC_DRAW);
    glVertexArrayVertexBuffer(vao, 0, geometry, 0, sizeof(Plate));
    for (int i = 0; i < 3; ++i) {
      glEnableVertexArrayAttrib(vao, i);
      glVertexArrayAttribFormat(vao, i, 3, GL_FLOAT, GL_FALSE, i * sizeof(V3));
      glVertexArrayAttribBinding(vao, i, 0);
    }
  }

public:
  Renderer() { buildRig(); }
  ~Renderer() {
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &geometry);
    glDeleteBuffers(1, &sprites);
  }
  void drawOpaque(const RenderFrame &f, const Simulation &s) {
    V3 axis = normalized(s.emitter - s.contact).render(),
       east = unit(cross(axis, std::abs(axis.z) < .9f ? V3{0, 0, 1} : V3{0, 1, 0}));
    rig.use();
    rig.set("vp", VoxelRenderer::view(f));
    rig.set("sun", f.sun);
    rig.set("origin", (s.emitter - f.eyeD).render() + axis * 47.f);
    rig.set("east", east);
    rig.set("up", axis);
    rig.set("north", cross(east, axis));
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(sceneDepthFunc(f));
    glDepthMask(GL_TRUE);
    glDisable(GL_CULL_FACE);
    glBindVertexArray(vao);
    glDrawArrays(GL_TRIANGLES, 0, vertices);
  }
  void drawHdr(const RenderFrame &f, GLuint depth, const Simulation &s) {
    V3 impact = (s.contact - f.eyeD).render();
    glBindTextureUnit(0, depth);
    glDisable(GL_DEPTH_TEST);
    glDepthMask(GL_FALSE);
    glDisable(GL_CULL_FACE);
    glEnable(GL_BLEND);
    glBlendEquation(GL_FUNC_ADD);
    glBlendFunc(GL_ONE, GL_ONE);
    beamShader.use();
    float tanF = std::tan(f.fov * .5f);
    beamShader.set("impact", impact);
    beamShader.set("source", (s.emitter - f.eyeD).render());
    beamShader.set("forward", f.forward);
    beamShader.set("right", f.right * (f.aspect * tanF));
    beamShader.set("up", f.up * tanF);
    beamShader.set("jitter", f.jitterX, f.jitterY);
    beamShader.set("beam", s.beam);
    beamShader.set("pilot", s.lock);
    beamShader.set("nearZ", f.nearZ);
    beamShader.set("time", s.time);
    beamShader.set("toolRadius", tools[s.mode].radius);
    beamShader.set("afterglow", s.scars.empty() ? 0.f : s.scars.back().heat());
    beamShader.set("thermalCount", int(s.scars.size()));
    beamShader.set("waves", int(s.rings.size()));
    std::array<float, 64> rings{};
    for (size_t i = 0; i < s.rings.size(); ++i) {
      auto &r = s.rings[i];
      V3 p = (r.p - f.eyeD).render();
      rings[4 * i] = p.x;
      rings[4 * i + 1] = p.y;
      rings[4 * i + 2] = p.z;
      rings[4 * i + 3] = r.age * r.speed;
    }
    glUniform4fv(beamShader.loc("fronts"), GLsizei(s.rings.size()),
                 rings.data());
    glBindVertexArray(vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    batch.clear();
    auto append = [&](const std::vector<Particle> &group, int kind) {
      for (auto &p : group) {
        // Ash billows keep widening as the column climbs and spreads.
        float spread = p.wet < 1.5f ? .06f * p.age : 0.f;
        float size = p.size * (kind == 1 ? 1.f + p.growth * p.age * (.8f + spread) : 1.f);
        batch.push_back({(p.p - f.eyeD).render(), size, p.v.render(), p.seed,
                         float(kind), p.age, p.life, p.wet});
      }
    };
    append(s.plume, 1);
    std::sort(batch.begin(), batch.end(),
              [&](const Sprite &a, const Sprite &b) {
                return dot(a.p, f.forward) > dot(b.p, f.forward);
              });
    int clouds = int(batch.size());
    append(s.ejecta, 0);
    append(s.sparks, 2);
    if (s.beam > 0) {
      auto rng = [](float k) {
        double x = std::sin(double(k) * 17.37) * 4375.1;
        return float(x - std::floor(x));
      };
      const float r = tools[s.mode].radius;
      V3 up = normalized(s.contact).render(),
         axis = normalized(s.emitter - s.contact).render(),
         east = unit(cross(up, std::abs(up.z) < .9f ? V3{0, 0, 1} : V3{1, 0, 0})),
         north = cross(up, east);
      // One jagged arc as a chain of tapered capsules, drawn twice: a broad
      // ionised sheath and the white-hot channel inside it.
      auto arc = [&](V3 from, V3 to, int levels, float width, float key,
                     float bright, float roughness) {
        // Midpoint displacement: every halving of a segment kicks its middle
        // sideways by a share of its length, so the arc is jagged at every
        // scale like a real leader.
        std::array<V3, 33> pts;
        int n = 1 << levels;
        pts[0] = from;
        pts[size_t(n)] = to;
        float salt = key;
        for (int stride = n; stride > 1; stride /= 2)
          for (int i = 0; i < n; i += stride) {
            V3 a = pts[size_t(i)], b = pts[size_t(i + stride)], d = b - a;
            float len = std::sqrt(dot(d, d));
            V3 side = unit(cross(d, up) + V3{1e-4f, 0, 0}),
               lift = unit(cross(side, d) + V3{0, 1e-4f, 0});
            salt += 1.618f;
            pts[size_t(i + stride / 2)] =
                (a + b) * .5f + (side * (rng(salt) - .5f) +
                                 lift * (rng(salt + 7.1f) - .5f)) *
                                    (2.f * roughness * len);
          }
        for (int j = 1; j <= n; ++j) {
          float t = float(j) / n;
          float taper = 1.f - .72f * (t - .5f / n);
          V3 mid = (pts[size_t(j - 1)] + pts[size_t(j)]) * .5f,
             step = pts[size_t(j)] - pts[size_t(j - 1)];
          // Brightness pulses along the channel as the current shifts.
          float pulse = .55f + .45f * rng(salt + 3.3f * j);
          batch.push_back({mid, width * 4.2f * taper, step, key, 3, 0,
                           .75f * bright * pulse, 1});
          batch.push_back({mid, width * taper, step, key, 3, 0,
                           1.8f * bright * pulse, 0});
        }
      };
      for (int id = 0; id < 3; ++id) {
        float key = std::floor(s.time * 12.f) + id * 31;
        float a = key * 2.33f + id * 2.1f;
        V3 from = impact + axis * (r * (.5f + 1.1f * rng(key + 3))) +
                  (east * (rng(key + 5) - .5f) + north * (rng(key + 7) - .5f)) *
                      (r * .25f);
        V3 to = impact + (east * std::cos(a) + north * std::sin(a)) *
                             (r * (.6f + .35f * rng(key + 11))) -
                up * (r * (.3f + .3f * rng(key + 13)));
        float width = .06f + .009f * r, bright = id == 2 ? .75f : 1.f;
        arc(from, to, 5, width, key, bright, .21f);
        // Forks leave the main channel and die out in the crater wall.
        for (int b = 0; b < 2; ++b) {
          float u = .25f + .5f * rng(key + 40 + b);
          V3 root = from + (to - from) * u;
          float turn = a + (rng(key + 50 + b) - .5f) * 2.6f;
          V3 tip = root + (east * std::cos(turn) + north * std::sin(turn)) *
                              (r * (.25f + .2f * rng(key + 60 + b))) -
                   up * (r * (.15f + .3f * rng(key + 70 + b)));
          arc(root, tip, 3, width * .55f * (1.f - .5f * u), key + 90 + b,
              .65f * bright, .26f);
        }
      }
    }
    if (!batch.empty()) {
      glNamedBufferData(sprites, GLsizeiptr(batch.size() * sizeof(Sprite)),
                        batch.data(), GL_STREAM_DRAW);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 11, sprites);
      spriteShader.use();
      spriteShader.set("vp", VoxelRenderer::view(f));
      spriteShader.set("right", f.right);
      spriteShader.set("up", f.up);
      spriteShader.set("forward", f.forward);
      spriteShader.set("nearZ", f.nearZ);
      spriteShader.set("sunInView", V3{dot(f.sun, f.right), dot(f.sun, f.up),
                                       -dot(f.sun, f.forward)});
      spriteShader.set("offset", 0);
      glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
      glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, clouds);
      glBlendFunc(GL_SRC_ALPHA, GL_ONE);
      spriteShader.set("offset", clouds);
      glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4,
                            GLsizei(batch.size()) - clouds);
    }
    glDisable(GL_BLEND);
    glDepthMask(GL_TRUE);
  }
};
} // namespace planet::mining
