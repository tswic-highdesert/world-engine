#pragma once
#include "planet_caves.hpp"
#include "planet_surface_shaders.hpp"
#include "planet_voxel_gpu.hpp"
#include "planet_voxel_surface_nets.hpp"

namespace planet {
inline const std::string voxelVertex =
    std::string("#version 460 core\n") + voxelVolumesGLSL + R"(
layout(location=0) in vec3 p;layout(location=1) in vec3 n;layout(location=2) in vec3 attributes;
uniform mat4 vp;uniform vec3 chunk,anchor,radial;uniform float height;
out vec3 rel,normal,details,world;out float altitude;
void main(){rel=chunk+p;
  // A one-cell collar sinks into the uncut base beyond the common clip
  // boundary. Its intersection hides the different terrain tessellations.
  float collar=smoothstep(.24,1.25,skinDistance(rel));
  rel-=radial*(.33*collar);
  normal=n;details=attributes;world=anchor+p;altitude=height+dot(radial,p);gl_Position=vp*vec4(rel,1.);}
)";
inline const std::string voxelFragment =
    std::string("#version 460 core\n") + voxelVolumesGLSL + orbitalThermalGLSL + gbuffer::outputs + pbrGLSL +
    skyProbeGLSL + shadowGLSL + farShadowGLSL + terrainLightGLSL + shelfBasaltGLSL + field::opticalShader + field::columnSampler + R"GLSL(
uniform vec3 materialOrigin,eyeInMaterial;
uniform int caveKind,caveCrystalCount;
uniform vec3 cavePortal,cavePortalDir,caveSkylight,caveSkylightDir,cavePool;
uniform float caveSkylightRadius,cavePoolLevel,cavePoolRadius,caveTime;
uniform vec3 caveCrystalPos[8],caveCrystalCol[8];
in vec3 rel,normal,details,world;in float altitude;
uniform vec3 radial;uniform float tableLevel;uniform vec4 mineWeathering;uniform sampler2D grain,stone;
layout(location=0) out vec4 color;
float caveCaustics(vec2 p,float t){
  mat2 r=mat2(.8,-.6,.6,.8);vec2 q=r*p;
  float a=sin(p.x*1.85+t*1.45+sin(p.y*1.55-t*1.15));
  float b=sin(q.x*2.45-t*1.25+cos(q.y*2.05+t*.95));
  return pow(clamp(.5+.25*(a+b),0.,1.),2.8);
}
void main(){
  if(skinDistance(rel)>1.28) discard;
  vec3 n=normalize(normal),view=normalize(-rel),halfway=normalize(view+sun);
  vec3 weight=pow(abs(n),vec3(4)); weight/=max(.001,dot(weight,vec3(1)));
  mat2 rot=mat2(.8,-.6,.6,.8);
  vec2 wYZ=rot*world.yz, wZX=rot*world.zx, wXY=rot*world.xy;
  vec3 gritFine=texture(grain,world.yz*.14).rgb*weight.x+texture(grain,world.zx*.14).rgb*weight.y+texture(grain,world.xy*.14).rgb*weight.z;
  vec3 gritMacro=texture(grain,wYZ*.031).rgb*weight.x+texture(grain,wZX*.031).rgb*weight.y+texture(grain,wXY*.031).rgb*weight.z;
  vec3 grit=mix(gritFine,gritMacro,.42);
  vec3 scanFine=texture(stone,world.yz*.23).rgb*weight.x+texture(stone,world.zx*.23).rgb*weight.y+texture(stone,world.xy*.23).rgb*weight.z;
  vec3 scanMacro=texture(stone,wYZ*.047+.37).rgb*weight.x+texture(stone,wZX*.047+.37).rgb*weight.y+texture(stone,wXY*.047+.37).rgb*weight.z;
  vec3 scan=mix(scanFine,scanMacro,.46);
  float rock=dot(scan,vec3(.26,.57,.17));
  float relief=rock+.30*grit.r;
  vec3 dx=dFdx(rel),dy=dFdy(rel),rx=cross(dy,n),ry=cross(n,dx);
  float det=dot(dx,rx);
  float bumpGain=caveKind>0?.145:.07;
  if(abs(det)>.000001)n=normalize(n-sign(det)*bumpGain*(dFdx(relief)*rx+dFdy(relief)*ry)/abs(det));
  float beds=altitude*1.85+dot(world,vec3(.014,-.021,.009))+.65*gritMacro.r+.35*gritFine.r;
  float lamina=smoothstep(.08,.32,fract(beds))*(1.-smoothstep(.76,.99,fract(beds)));
  vec3 strata[6]=vec3[](vec3(.085,.058,.033),vec3(.226,.128,.071),vec3(.34,.225,.135),
    vec3(.16,.166,.158),vec3(.084,.093,.104),vec3(.245,.229,.194));
  float m=clamp(details.y,0.,5.);
  vec3 soil=mix(strata[int(floor(m))],strata[int(ceil(m))],fract(m));
  float exposed=smoothstep(.3,2.2,details.x);
  float deepCut=smoothstep(4.5,14.,details.x);
  float upward=dot(n,radial);
  float benchWall=1.-smoothstep(.35,.78,upward);
  soil*=.50+.61*rock+.49*grit.g+exposed*(.33*lamina+.13*cos(1.45*beds));
  soil*=mix(vec3(1.),.60+1.1*scan,.58);
  float seam=1.-smoothstep(.015,.12,abs(fract(beds*.48+grit.g*.24)-.5));
  soil*=1.-.32*seam*exposed;
  // Freshly cut deep benches expose sharper unweathered strata and subtle
  // iron/copper mineral vein bands along steep risers versus dusty berms.
  float oreBand=deepCut*benchWall*smoothstep(.58,.86,sin(altitude*.62+gritMacro.b*4.5)*.5+.5)*(.45+.55*gritFine.r);
  vec3 freshRock=mix(soil*vec3(1.06,1.02,.96),vec3(.31,.155,.075)*(.65+.7*rock),oreBand*.55);
  soil=mix(soil,freshRock,deepCut*.65);
  float roadDust=smoothstep(.72,.94,upward)*smoothstep(.6,2.2,abs(details.x))*smoothstep(4.2,4.9,m);
  soil=mix(soil,vec3(.285,.252,.206)*(.76+.42*gritMacro.g),roadDust*.55);
  soil=mix(vec3(.14,.138,.102)*(.73+.58*rock),soil,smoothstep(.07,.58,abs(details.x)));
  float damp=(1.-smoothstep(-.8,2.4,altitude-tableLevel))*(.63+.37*grit.b);
  soil=mix(soil*(1.-.46*damp),vec3(.79,.85,.88),smoothstep(1900.,2600.,altitude)*smoothstep(.50,.82,upward));
  float rough=mix(.94,.58,damp);
  // Stage 2: Environmental weathering progression on excavated benches & spoil heaps
  // (mineWeathering = age, benchDustAccum, runoffStreakIntensity, perimeterRegrowth).
  if(mineWeathering.x>.001) {
    float wxDust=mineWeathering.y, wxRun=mineWeathering.z, wxMoss=mineWeathering.w;
    float cutOrHeap=smoothstep(.15,1.2,abs(details.x));
    // 1. Windblown dust blanket on horizontal bench berms, spoil terraces, & sheltered crevices.
    vec3 dustCol=mix(vec3(.305,.268,.205),vec3(.245,.218,.172),gritMacro.b)*(.80+.38*gritFine.g);
    float dustCover=wxDust*cutOrHeap*(.22+.78*smoothstep(.42,.88,upward)+.28*(1.-details.z))*
                    (.55+.45*gritMacro.r);
    soil=mix(soil,dustCol,clamp(dustCover*.74,0.,.82));
    rough=mix(rough,.97,clamp(dustCover*.65,0.,1.));
    // 2. Vertical rainwash runoff streaks & iron-oxide rills down steep pit walls & spoil flanks.
    vec3 tRef=abs(radial.z)<.9?vec3(0.,0.,1.):vec3(0.,1.,0.);
    vec3 tE=normalize(cross(tRef,radial)), tN=cross(radial,tE);
    vec2 hCoord=vec2(dot(world,tE),dot(world,tN));
    float rillA=texture(grain,vec2(dot(hCoord,vec2(.78,.62))*.22,altitude*.014)).r;
    float rillB=texture(grain,vec2(dot(hCoord,vec2(-.62,.78))*.46+2.1,altitude*.024)).g;
    float rillC=texture(stone,vec2(dot(hCoord,vec2(.44,-.89))*.64,altitude*.020)).r;
    float streakMask=smoothstep(.40,.78,.46*rillA+.34*rillB+.20*rillC);
    float steepFace=(1.-smoothstep(.26,.74,upward))*cutOrHeap;
    float runStrength=wxRun*steepFace*streakMask;
    vec3 stainTint=mix(soil*.34,vec3(.21,.105,.055)*(.72+.48*rock),.42*rillB);
    soil=mix(soil,stainTint,clamp(runStrength*.92,0.,.84));
    rough=mix(rough,.64,clamp(runStrength*.50,0.,1.));
    // 3. Slow perimeter moss, lichen & pioneer scrub along upper pit rims, bench toes & spoil skirts.
    float rimZone=1.-smoothstep(1.8,14.5,details.x);
    float spoilSkirt=smoothstep(-.15,-2.2,details.x)*(1.-smoothstep(2.8,12.5,-details.x));
    float cornerPocket=smoothstep(.52,.94,1.-details.z)*smoothstep(.35,.82,upward);
    float growthHabitat=clamp(max(max(rimZone*smoothstep(.42,.88,upward),spoilSkirt*smoothstep(.38,.84,upward)),
                                  cornerPocket*.90),0.,1.)*cutOrHeap;
    float clump=smoothstep(.38,.78,.58*gritMacro.g+.42*gritFine.r);
    float mossAmt=clamp(wxMoss*growthHabitat*clump*1.20,0.,.84);
    vec3 mossCol=mix(vec3(.088,.142,.054),vec3(.175,.198,.098),gritFine.b)*(.72+.55*rock);
    soil=mix(soil,mossCol,mossAmt);
    float lichenAmt=clamp(wxMoss*(1.-mossAmt)*cutOrHeap*smoothstep(.64,.90,gritFine.r)*
                          smoothstep(.48,.88,upward)*.36,0.,.36);
    soil=mix(soil,vec3(.245,.252,.178)*(.8+.4*rock),lichenAmt);
    rough=mix(rough,.95,mossAmt*.7);
  }
  vec3 emission=vec3(0.);
  float skyOpen=details.z;
  vec3 caveBounce=vec3(0.);
  if(caveKind>0) {
    float caveDist=length(rel-cavePortal);
    float caveMask=1.-smoothstep(68.,118.,caveDist);
    if(caveMask>.001) {
      float insideAlong=dot(rel-cavePortal,cavePortalDir);
      // Smooth interior sky-occlusion falloff without light leaking through solid roofs.
      float portalFalloff=1.-smoothstep(-4.,16.,insideAlong);
      float skyShaft=0.;
      if(caveSkylightRadius>.2) {
        vec3 toSk=rel-caveSkylight;
        float axial=dot(toSk,caveSkylightDir);
        vec3 perp=toSk-caveSkylightDir*axial;
        skyShaft=(1.-smoothstep(caveSkylightRadius*.7,caveSkylightRadius*2.8,length(perp)))*
                 smoothstep(-3.,2.,axial);
      }
      float interiorOcc=mix(skyOpen,min(skyOpen,max(.022,max(portalFalloff*.75,skyShaft*.88))),smoothstep(-1.,9.,insideAlong)*caveMask);
      skyOpen=mix(skyOpen,interiorOcc,caveMask);
      // Multi-scale anti-tiled fractured rock variation (zero periodic altitude stripes!).
      vec2 w3=mat2(.6,-.8,.8,.6)*world.xz*.073+world.y*.041;
      vec3 rockDetail=texture(stone,w3).rgb;
      float fracture=1.-smoothstep(.02,.14,abs(gritFine.r-.5)+abs(gritMacro.g-.5)*.55);
      float cragTone=clamp(.42+.78*rock+.38*(rockDetail.g-.5)+.30*(grit.r-.5),.24,1.38);
      if(caveKind==1) {
        // Jungle Limestone Grotto: warm weathered karst limestone, dark damp fissures,
        // rich sunlit emerald moss carpeting the entrance arch & skylight rim,
        // warm golden skylight bounce, and delicate emerald pool caustics near the water.
        vec3 lime=mix(vec3(.078,.072,.064),vec3(.245,.218,.178),smoothstep(.22,.82,rock*.62+gritMacro.r*.38));
        lime*=cragTone*(1.-.38*fracture);
        float dripSheen=smoothstep(.54,.84,gritFine.b)*benchWall;
        lime=mix(lime,vec3(.205,.188,.152),dripSheen*.32);
        float mossMask=smoothstep(.16,.72,upward)*smoothstep(.12,.52,skyOpen)*(.48+.52*gritMacro.g);
        float archMoss=smoothstep(-.15,.45,upward)*(1.-smoothstep(-12.,10.,insideAlong))*smoothstep(.25,.70,grit.g);
        float moss=clamp(max(mossMask,archMoss*.85),0.,1.);
        lime=mix(lime,mix(vec3(.034,.118,.026),vec3(.115,.208,.042),gritFine.r),moss*.90);
        soil=mix(soil,lime,caveMask*.96);
        rough=mix(rough,mix(.64,.26,dripSheen),caveMask*(1.-moss*.55));
        if(caveSkylightRadius>.2) {
          vec3 toSk=caveSkylight-rel;
          float sd=length(toSk);
          float skAtten=exp(-sd/(caveSkylightRadius*3.5));
          float skFacing=max(.10,dot(n,toSk/max(.1,sd)));
          caveBounce+=soil*vec3(.74,.68,.46)*skFacing*skAtten*1.25*caveMask;
        }
        if(cavePoolRadius>.5) {
          vec3 toPool=cavePool-rel;
          float pd=length(toPool);
          float cNet=caveCaustics(world.xz*.58+world.y*.16,caveTime);
          float ceilingFace=clamp(.25-.75*upward,0.,1.);
          float pAtten=exp(-pd/(cavePoolRadius*1.65));
          caveBounce+=soil*vec3(.07,.54,.42)*(.28+1.25*cNet)*ceilingFace*pAtten*1.10*caveMask;
        }
      } else if(caveKind==2) {
        // Highland Basalt Lava Tube: deep obsidian-charcoal fluted volcanic basalt,
        // fractured floor slabs, hairline glowing geothermal crystal veins, and rich
        // warm amber-gold + hydrothermal cyan-teal crystal point-light bounce!
        vec2 warp=vec2(gritMacro.r-.5,gritMacro.g-.5)*2.4;
        float fluteA=sin(dot(world.xz+warp,vec2(.72,.69))*2.3+gritFine.r*1.8);
        float fluteB=cos(dot(world.xz-warp,vec2(-.64,.77))*1.7-gritMacro.b*2.1);
        float flute=smoothstep(-.15,.72,.5*(fluteA+fluteB))*benchWall;
        float slabCrack=1.-smoothstep(.018,.085,min(abs(fract(world.x*.34+gritMacro.r*.42)-.5),
                                                    abs(fract(world.z*.34-gritMacro.g*.42)-.5)));
        vec3 lava=mix(vec3(.018,.021,.026),vec3(.064,.068,.074),rock*.52+flute*.48)*cragTone;
        lava*=1.-.48*slabCrack*smoothstep(.52,.86,upward);
        lava*=1.-.36*fracture;
        // Subtle oxidized iron/sulfur patina in deep rock joints.
        float crust=smoothstep(.68,.92,gritMacro.b)*benchWall;
        lava=mix(lava,vec3(.115,.062,.034),crust*.38);
        soil=mix(soil,lava,caveMask*.98);
        rough=mix(rough,mix(.62,.22,flute),caveMask);
        // Razor-sharp hairline mineral crystal fissures near crystal cluster anchors.
        float crackA=1.-smoothstep(.004,.026,abs(gritFine.r-.5+(gritMacro.g-.5)*.28));
        float crackB=1.-smoothstep(.004,.022,abs(gritFine.b-.5-(gritMacro.r-.5)*.24));
        float hairline=max(crackA*smoothstep(.35,.70,gritMacro.r),crackB*smoothstep(.40,.75,gritMacro.b));
        for(int ci=0;ci<caveCrystalCount && ci<8;++ci) {
          vec3 toC=caveCrystalPos[ci]-rel;
          float d2=dot(toC,toC);
          float d=sqrt(max(.01,d2));
          vec3 lDir=toC/d;
          float atten=1./(1.+.055*d2+.0035*d2*d);
          float ndl=max(.16,dot(n,lDir));
          float spec=pow(max(0.,dot(n,normalize(lDir+view))),mix(14.,56.,1.-rough));
          caveBounce+=(soil*ndl*3.4+vec3(.09)*spec)*caveCrystalCol[ci]*atten*caveMask;
          float veinMask=exp(-d*.58)*hairline;
          emission+=caveCrystalCol[ci]*(veinMask*.68)*caveMask;
        }
        if(caveSkylightRadius>.2) {
          vec3 toSk=caveSkylight-rel;
          float sd=length(toSk);
          caveBounce+=soil*vec3(.30,.46,.66)*max(.08,dot(n,toSk/max(.1,sd)))*exp(-sd/(caveSkylightRadius*3.8))*caveMask;
        }
      } else if(caveKind==3) {
        // Coastal Sea Cave: wave-scoured dark charcoal coastal basalt, glossy wet
        // splash zone, deep arch framing contrast, and vivid dancing sky-lit
        // turquoise ocean caustics shimmering across the wet rock ceiling!
        float splash=1.-smoothstep(1.2,6.2,altitude-cavePoolLevel+1.5*(gritMacro.r-.5));
        float algae=smoothstep(-.2,.45,altitude-cavePoolLevel)*(1.-smoothstep(.8,2.2,altitude-cavePoolLevel))*gritFine.g;
        vec3 seaRock=mix(vec3(.024,.028,.034),vec3(.086,.082,.074),rock*.58+grit.g*.42)*cragTone;
        seaRock*=1.-.38*fracture;
        seaRock=mix(seaRock,vec3(.024,.062,.038),algae*.58);
        seaRock*=mix(1.,.44,splash);
        soil=mix(soil,seaRock,caveMask*.96);
        rough=mix(rough,mix(.74,.16,splash),caveMask);
        float seaFacing=clamp(.22+.78*dot(n,-cavePortalDir),0.,1.);
        float ceilFactor=clamp(.22-.78*upward,0.,1.);
        float mouthFade=exp(-max(0.,insideAlong)/24.);
        float cNet=caveCaustics(world.xz*.48+world.y*.14,caveTime*1.15);
        vec3 surfBounceCol=vec3(.06,.56,.68);
        caveBounce+=soil*surfBounceCol*(.18+1.55*cNet)*ceilFactor*mouthFade*2.10*caveMask;
        caveBounce+=soil*vec3(.24,.58,.72)*seaFacing*mouthFade*.42*caveMask;
        vec3 reflMouth=normalize(-cavePortalDir+radial*.10);
        float wetGlint=pow(max(0.,dot(reflect(-view,n),reflMouth)),mix(10.,42.,splash))*splash*mouthFade;
        caveBounce+=vec3(.18,.58,.70)*wetGlint*.42*caveMask;
      }
    }
  }
  if(thermalCount>0) emission=thermalRock(rel,max(seam*(1.3-.3*details.z),1.-details.z),
      smoothstep(.45,.88,upward)*smoothstep(1.2,5.5,details.x),soil,rough);
  if(altitude < -5. && canyonShelf(radial)>.0 && altitude> -145.) {
    shelfBasalt(grain,stone,materialOrigin,eyeInMaterial+rel,altitude,radial,dx,dy,abs(dot(normalize(normal),radial)),rock,1.,soil,n);
    vec3 light=-refract(-sun,radial,1./1.333);
    float shadow=terrainShadow(rel,n,radial,altitude);
    vec3 irradiance=sunColorAt(radial,altitude)*max(dot(n,light),0.)*shadow
                   +skyIrradiance(n,radial,sun)*details.z;
    vec3 trans=bandRGB(reefThrough(-altitude,-altitude,columnAt(radial)));
    storeMaterial(soil,n);
    color=vec4(soil*(trans*irradiance+.24*details.z/(1.+.018*dot(rel,rel))),1.);
    return;
  }
  float a=rough*rough, nl=max(0.,dot(n,sun)),nv=max(.001,dot(n,view));
  vec3 F=fresnelSchlick(vec3(.027),max(0.,dot(view,halfway)));
  vec3 direct=(soil*(1.-F)+F*PI*distributionGGX(max(dot(n,halfway),0.),a)*visibilityGGX(nv,nl,a))*nl;
  storeMaterial(soil,n);
  color=vec4(emission+caveBounce+direct*sunColorAt(radial,altitude)*terrainShadow(rel,n,radial,altitude)+surfaceAmbient(soil,vec3(.027),rough,n,view,radial,skyOpen),1.);
}
)GLSL";
inline const std::string voxelCasterFragment =
    std::string("#version 460 core\n") + voxelVolumesGLSL +
    "in vec3 rel;void main(){if(skinDistance(rel)>1.28) discard;}";
// Render the moving free surface across newly open wet columns. The original
// sea mesh only spans its old shoreline and cannot reach a newly dug basin.
inline const char *sculptWaterVertex = R"(#version 460 core
uniform mat4 vp;uniform vec3 waterEye,waterEast,waterNorth,radial;
uniform vec4 waterGrid,waterPatch;uniform int width;uniform float plane;
uniform sampler2D waterSurface;
uniform int chamber;
layout(std430,binding=9) readonly buffer ChamberCells { vec4 columns[]; };
uniform vec3 cellEast,cellNorth;
out vec3 rel;out vec2 cells;
void main(){
  const ivec2 corner[6]=ivec2[](ivec2(0,0),ivec2(1,0),ivec2(1,1),ivec2(0,0),ivec2(1,1),ivec2(0,1));
  int id=gl_VertexID/6;
  if(chamber!=0) {
    vec4 tile=columns[id];
    vec2 offset=vec2(corner[gl_VertexID%6])-.5;
    rel=tile.xyz+tile.w*(cellEast*offset.x+cellNorth*offset.y);
    cells=vec2(0);gl_Position=vp*vec4(rel,1.);return;
  }
  vec2 m=waterPatch.xy+vec2(ivec2(id%width,id/width)+corner[gl_VertexID%6])*waterGrid.z;
  cells=m/waterGrid.z+waterGrid.xy;
  float stage=textureLod(waterSurface,cells*waterGrid.w,0.).r;
  rel=normalize(waterEast)*m.x+normalize(waterNorth)*m.y-waterEye+radial*(plane+stage-dot(m,m)/(2.*WORLD_RADIUS_M));
  gl_Position=vp*vec4(rel,1.);
}
)";
inline const std::string sculptWaterFragment =
    std::string("#version 460 core\n") + voxelVolumesGLSL + orbitalThermalGLSL + gbuffer::outputs + pbrGLSL +
    skyProbeGLSL + shadowGLSL + farShadowGLSL + terrainLightGLSL + oceanGLSL +
    material_texture::stochasticGLSL + planetWaterGLSL + voxelSheetGLSL + R"(
in vec3 rel;in vec2 cells;uniform int chamber;uniform vec3 radial;uniform float plane;uniform sampler2D fluid;layout(location=0) out vec4 color;
void main(){
  storeWater();
  if(chamber!=0) {
    bool open=false;
    float wallDist=1e20;
    for(int i=0;i<voxelCount;++i) {
      Sculpt s=brushLog[i];int kind=int(s.up.w);
      vec3 q=rel-s.a.xyz;
      float distance=brushDistance(rel,s)-s.a.w;
      if(kind==2) {
        vec3 extent=abs(vec3(dot(q,s.east.xyz),dot(q,s.up.xyz),dot(q,cross(s.up.xyz,s.east.xyz))))-s.halfSize.xyz;
        distance=max(extent.x,max(extent.y,extent.z));
      } else if(kind==4 || kind==5) {
        distance=benchDistance(q,s);
      } else if(kind==6) {
        distance=rampDistance(rel,s);
      }
      if(distance<.02) {
        open=(kind==0 || kind==4);
        if(open) wallDist=min(wallDist,abs(distance));
      }
    }
    if(!open) discard;
    vec3 v=normalize(-rel);
    float side=dot(v,radial);
    vec3 upN=side>=0. ? radial : -radial;
    vec3 tRef=abs(radial.z)<.9 ? vec3(0.,0.,1.) : vec3(0.,1.,0.);
    vec3 tE=normalize(cross(tRef,radial)), tN=cross(radial,tE);
    vec2 wp=vec2(dot(rel+waterEye,tE),dot(rel+waterEye,tN));
    float t=waterClock.x;
    vec2 rA=texture(grain,wp*.19+vec2(.04,-.03)*t).rg-.5;
    vec2 rB=texture(grain,wp*.43-vec2(.03,.05)*t).gb-.5;
    vec2 tilt=(rA*.55+rB*.45)*.085;
    vec3 n=normalize(upN-tE*tilt.x-tN*tilt.y);
    float nv=clamp(dot(n,v),.001,1.);
    float fres=.02+.98*pow(1.-nv,5.);
    vec3 sky=skyIrradiance(radial,radial,sun);
    vec3 lit=sunColorAt(radial,plane)*max(0.,dot(radial,sun));
    // Wall-contact meniscus sheen where tunnel water clings to rough stone.
    float meniscus=1.-smoothstep(.04,.38,wallDist);
    if(side>=0.) {
      vec3 waterCol=vec3(.014,.058,.062)*(lit*.35+sky*.75+.16);
      vec3 refl=nightMirror(skyReflection(reflect(-v,n),radial,sun,.22),radial)*.55+vec3(.05,.09,.10)*sky;
      vec3 col=mix(waterCol,refl,clamp(fres*.85+.08,0.,1.));
      col=mix(col,vec3(.24,.36,.38)*(sky+.25),meniscus*.38);
      color=vec4(col,1.);
    } else {
      // Viewing the water meniscus from underwater inside a flooded tunnel:
      // bright Snell's window overhead fading into teal total internal reflection.
      float snell=smoothstep(.64,.82,nv);
      vec3 tir=vec3(.012,.068,.078)*(sky*.65+.22);
      vec3 windowCol=mix(vec3(.06,.19,.20),vec3(.28,.44,.42),snell)*(sky+lit*.35+.18);
      vec3 col=mix(tir,windowCol,snell);
      col=mix(col,vec3(.22,.34,.36),meniscus*.28);
      color=vec4(col,1.);
    }
    return;
  }
  if(!sculptSheet(rel,radial))discard;
  vec2 uv=cells*waterGrid.w;
  float depth=texture(fluid,uv).r;
  if(depth<.018 || texture(waterShape,uv).a<.12)discard;
  LiveWater live=liveWater(rel);float speed=length(live.velocity);
  float footprint=max(length(dFdx(rel)),length(dFdy(rel)));
  vec3 v=normalize(-rel);float spread=footprint/max(dot(v,radial),.12),ruffle=clamp(.8+.30*speed,.4,1.9);
  Sea sea=seaSurface(vec3(cells.x,plane,cells.y)*waterGrid.z,radial,spread,.55,0.);
  vec3 curve,n=liveNormal(live,radial,sea.normal,.4,spread,ruffle,curve);
  float nv=clamp(dot(n,v),.001,1.),fres=.02+.98*pow(1.-nv,5.);
  vec3 lit=sunColorAt(radial,plane)*terrainShadow(rel,n,radial,plane);
  vec3 sky=skyIrradiance(radial,radial,sun);
  float focus=liveFocus(live,cells,depth,max(.35,dot(sun,radial)),1.5*footprint,1.5*ruffle);
  vec3 bottom=mix(vec3(.065,.082,.057),vec3(.145,.129,.09),texture(grain,cells*.05).r);
  vec3 body=seaBody(bottom,depth,sqrt(1.-(1.-nv*nv)/1.77),max(dot(radial,sun),0.),lit*focus,sky,vec3(.012,.101,.085),.85);
  vec3 mirror=nightMirror(skyReflection(reflect(-v,n),radial,sun,sea.roughness),radial);
  float froude=speed/sqrt(WORLD_GRAVITY*max(.03,depth));
  live.foam=clamp(live.foam+.38*smoothstep(.65,1.6,froude),0.,1.);
  float foam=liveFroth(live,(rel+waterEye).xz,footprint);
  color=vec4(mix(mix(body,mirror,fres)+lit*seaGlitter(n,v,sun,sea.roughness),
                 vec3(.86,.90,.88)*(lit*(.30+.70*max(0.,dot(radial,sun)))+sky*1.5),foam),1.);
}
)";
class VoxelRenderer {
  struct Batch {
    GLuint vao = 0, vbo = 0, ibo = 0;
    GLsizei count = 0;
    uint64_t revision = 0;
    ~Batch() {
      glDeleteBuffers(1, &ibo);
      glDeleteBuffers(1, &vbo);
      glDeleteVertexArrays(1, &vao);
    }
    void upload(const VoxelMesh &m) {
      count = GLsizei(m.indices.size());
      if (!count)
        return;
      if (!vao) {
        glCreateVertexArrays(1, &vao);
        glCreateBuffers(1, &vbo);
        glCreateBuffers(1, &ibo);
        glVertexArrayVertexBuffer(vao, 0, vbo, 0, sizeof(VoxelVertex));
        glVertexArrayElementBuffer(vao, ibo);
        for (int i = 0; i < 3; ++i) {
          glEnableVertexArrayAttrib(vao, i);
          glVertexArrayAttribFormat(vao, i, 3, GL_FLOAT, GL_FALSE, i * 12);
          glVertexArrayAttribBinding(vao, i, 0);
        }
      }
      glNamedBufferData(vbo, m.vertices.size() * sizeof(VoxelVertex),
                        m.vertices.data(), GL_STATIC_DRAW);
      glNamedBufferData(ibo, m.indices.size() * 4, m.indices.data(),
                        GL_STATIC_DRAW);
    }
  };
  Program land{voxelVertex.c_str(), voxelFragment.c_str()},
      caster{voxelVertex.c_str(), voxelCasterFragment.c_str()};
  Program water{sculptWaterVertex, sculptWaterFragment.c_str()};
  GLuint waterVao = 0, chamberBuffer = 0;
  std::array<GLuint, 10> times{};
  std::array<bool, 5> submitted{};
  bool profile = std::getenv("OUTCROP_VOXEL_STATS") != nullptr;
  void mark(int pass, bool end) {
    if (profile) {
      glQueryCounter(times[2 * pass + int(end)], GL_TIMESTAMP);
      submitted[pass] = end;
    }
  }
  std::map<PlanetVoxels::Key, Batch> chunks;
  VoxelVolumes volumes;
  std::vector<PlanetVoxels::Key> visible, camVisible;
  void drawChunks(Program &p, const RenderFrame &f, const Matrix &vp,
                  const std::vector<PlanetVoxels::Key> &list) {
    if (list.empty())
      return;
    p.use();
    p.set("vp", vp);
    for (auto k : list) {
      auto &batch = chunks.at(k);
      if (!batch.count)
        continue;
      Axis o = PlanetVoxels::origin(k);
      p.set("chunk", (o - f.eyeD).render());
      p.set("radial", normalized(o).render());
      p.set("anchor",
            V3{float(std::fmod(o.x, 4096.)), float(std::fmod(o.y, 4096.)),
               float(std::fmod(o.z, 4096.))});
      p.set("height", float(PlanetVoxels::altitude(o)));
      glBindVertexArray(batch.vao);
      glDrawElements(GL_TRIANGLES, batch.count, GL_UNSIGNED_INT, nullptr);
    }
  }

public:
  void setCaveLighting(const caves::CaveGpuUniforms &u) {
    land.use();
    land.set("caveKind", u.kind);
    land.set("caveCrystalCount", u.crystalCount);
    if (u.kind > 0) {
      land.set("cavePortal", u.portalRel);
      land.set("cavePortalDir", u.portalDir);
      land.set("caveSkylight", u.skylightRel);
      land.set("caveSkylightDir", u.skylightDir);
      land.set("caveSkylightRadius", u.skylightRadius);
      land.set("cavePool", u.poolRel);
      land.set("cavePoolLevel", u.poolLevel);
      land.set("cavePoolRadius", u.poolRadius);
      land.set("caveTime", u.time);
      if (u.crystalCount > 0) {
        glUniform3fv(land.loc("caveCrystalPos[0]"), 8, &u.crystalPos[0].x);
        glUniform3fv(land.loc("caveCrystalCol[0]"), 8, &u.crystalCol[0].x);
      }
    }
  }
  void thermalScars(int n) {
    glProgramUniform1i(land.id, land.loc("thermalCount"), n);
    glProgramUniform1i(water.id, water.loc("thermalCount"), n);
  }
  GLuint brushBuffer() const { return volumes.handle(); }
  GLuint landProgram() const { return land.id; }
  GLuint casterProgram() const { return caster.id; }
  GLuint waterProgram() const { return water.id; }
  int cameraEditCount() const { return volumes.cameraCount(); }
  bool hasCameraChunks() const { return !camVisible.empty(); }
  std::array<float, 4> volumeBounds() const { return volumes.bounds(); }
  std::array<float, 4> cameraVolumeBounds() const {
    return volumes.cameraBounds();
  }
  VoxelRenderer() {
    glCreateVertexArrays(1, &waterVao);
    if (profile)
      glGenQueries(times.size(), times.data());
  }
  double milliseconds(int pass) const {
    if (!submitted[pass])
      return 0;
    GLuint64 a, b;
    glGetQueryObjectui64v(times[2 * pass], GL_QUERY_RESULT, &a);
    glGetQueryObjectui64v(times[2 * pass + 1], GL_QUERY_RESULT, &b);
    return double(b - a) * 1.e-6;
  }
  ~VoxelRenderer() {
    if (profile)
      glDeleteQueries(times.size(), times.data());
    glDeleteVertexArrays(1, &waterVao);
    glDeleteBuffers(1, &chamberBuffer);
  }
  int prepare(const PlanetVoxels &v, const RenderFrame &f) {
    submitted.fill(false);
    visible.clear();
    camVisible.clear();
    for (auto it = chunks.begin(); it != chunks.end();) {
      if (!v.chunks().count(it->first))
        it = chunks.erase(it);
      else
        ++it;
    }
    // Keep nearby shadow casters. Outside the local window stream only edits
    // in view, including the target of a strike seen from an orbital scout.
    double tanY = std::tan(.5 * f.fov), tanX = tanY * f.aspect;
    double secX = std::sqrt(1. + tanX * tanX),
           secY = std::sqrt(1. + tanY * tanY);
    auto inFrustum = [&](Axis p, double bound) {
      Axis d = p - f.eyeD;
      double z = inner(d, axis(f.forward));
      return z > -bound &&
             std::abs(inner(d, axis(f.right))) <= z * tanX + bound * secX &&
             std::abs(inner(d, axis(f.up))) <= z * tanY + bound * secY &&
             PlanetVoxels::distanceToSegment({}, f.eyeD, p) >= radius - 8000. - bound;
    };
    auto inView = [&](Axis p, double bound) {
      Axis d = p - f.eyeD;
      if (inner(d, d) <= (12000. + bound) * (12000. + bound)) return true;
      return inFrustum(p, bound);
    };
    int count = volumes.bindPartitioned(
        v, f.eyeD,
        [&](const PlanetVoxels::Edit &e) {
          Axis extent = e.b - e.a;
          return inView((e.a + e.b) * .5,
                        e.reach() + .5 * std::sqrt(inner(extent, extent)) + 2.);
        },
        [&](const PlanetVoxels::Edit &e) {
          Axis extent = e.b - e.a;
          return inFrustum((e.a + e.b) * .5,
                           e.reach() + .5 * std::sqrt(inner(extent, extent)) + 4.);
        });
    voxelCount(land, volumes.cameraCount(), volumes.cameraBounds());
    voxelCount(caster, count, volumes.bounds());
    voxelCount(water, volumes.cameraCount(), volumes.cameraBounds());
    if (count)
      for (auto &[k, ids] : v.chunks()) {
        constexpr double half = .5 * PlanetVoxels::span;
        Axis mid = PlanetVoxels::origin(k) + Axis{half, half, half};
        bool cam = inFrustum(mid, 1.733 * half + 2.);
        if (!cam && !inView(mid, 1.733 * half))
          continue;
        auto &batch = chunks[k];
        if (batch.revision != v.revision(k)) {
          batch.upload(VoxelMesh::build(v, k));
          batch.revision = v.revision(k);
        }
        visible.push_back(k);
        if (cam)
          camVisible.push_back(k);
      }
    return count;
  }
  void drawCasters(const RenderFrame &f, const Matrix &vp, int cascade) {
    mark(cascade, false);
    drawChunks(caster, f, vp, visible);
    mark(cascade, true);
  }
  static Matrix view(const RenderFrame &f) {
    return sceneProjection(f) *
           Matrix{{f.right.x, f.up.x, -f.forward.x, 0, f.right.y, f.up.y,
                   -f.forward.y, 0, f.right.z, f.up.z, -f.forward.z, 0, 0, 0, 0,
                   1}};
  }
  void drawWater(const RenderFrame &f, const SurfaceLighting &light,
                 const PlanetVoxels &v, float level, GLuint fluid,
                 const std::vector<PlanetVoxels::Cavity> &cavities) {
    const auto &w = *light.water;
    if (!w.live)
      return;
    double xmin = w.halfExtent, xmax = -xmin, zmin = xmin, zmax = xmax;
    for (const auto &e : v.edits()) {
      if (inner(e.up(), normalized(f.eyeD)) < .99)
        continue;
      for (Axis p : {e.a, e.b}) {
        V3 q = (p - f.eyeD).render() + w.eye;
        double x = dot(q, w.east), z = dot(q, w.north),
               r = e.reach() + 2 * w.cell;
        xmin = std::min(xmin, x - r);
        xmax = std::max(xmax, x + r);
        zmin = std::min(zmin, z - r);
        zmax = std::max(zmax, z + r);
      }
    }
    auto cell = [&](double x) {
      return std::clamp(int(std::floor(x / w.cell)), -255, 255);
    };
    int x = cell(xmin), z = cell(zmin), nx = cell(xmax) - x + 1,
        nz = cell(zmax) - z + 1;
    bool hasWetCavities = std::any_of(cavities.begin(), cavities.end(), [&](const auto &c) {
      return c.volume > .00001 && !c.columns.empty() &&
             inner(c.columns.front().dir, normalized(f.eyeD)) >= .99999;
    });
    if ((nx <= 0 || nz <= 0) && !hasWetCavities)
      return;
    mark(4, false);
    water.use();
    light.apply(water, 0);
    water.set("vp", view(f));
    water.set("chamber", 0);
    water.set("width", std::max(1, nx));
    water.set("waterPatch", x * w.cell, z * w.cell, 0.f, 0.f);
    water.set("plane", level);
    water.set("radial", unit(cross(w.east, w.north)));
    water.set("fluid", 17);
    glBindTextureUnit(17, fluid);
    glBindVertexArray(waterVao);
    glDisable(GL_CULL_FACE);
    if (nx > 0 && nz > 0)
      glDrawArrays(GL_TRIANGLES, 0, nx * nz * 6);
    for (const auto &c : cavities) {
      if (c.volume <= .00001 ||
          inner(c.columns.front().dir, normalized(f.eyeD)) < .99999)
        continue;
      std::vector<std::array<float, 4>> tiles;
      double stage = c.stage();
      for (const auto &col : c.columns)
        if (stage > col.floor && stage < col.roof) {
          V3 p = (col.dir * (radius + stage) - f.eyeD).render();
          tiles.push_back({p.x, p.y, p.z, float(c.cell)});
        }
      if (tiles.empty())
        continue;
      if (!chamberBuffer)
        glCreateBuffers(1, &chamberBuffer);
      glNamedBufferData(chamberBuffer,
                        GLsizeiptr(tiles.size() * sizeof(tiles[0])),
                        tiles.data(), GL_STREAM_DRAW);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 9, chamberBuffer);
      water.set("chamber", 1);
      water.set("cellEast", c.east.render());
      water.set("cellNorth", c.north.render());
      glDrawArrays(GL_TRIANGLES, 0, GLsizei(tiles.size() * 6));
    }
    mark(4, true);
  }
  void draw(const RenderFrame &f, const SurfaceLighting &light, float level,
            GLuint stone, std::array<float, 4> mineWeathering = {0.f, 0.f, 0.f, 0.f}) {
    mark(3, false);
    land.use();
    light.apply(land, 0);
    land.set("tableLevel", level);
    land.set("mineWeathering", mineWeathering[0], mineWeathering[1],
             mineWeathering[2], mineWeathering[3]);
    land.set("stone", 8);
    glBindTextureUnit(8, stone);
    drawChunks(land, f, view(f), camVisible);
    mark(3, true);
  }
};
} // namespace planet
