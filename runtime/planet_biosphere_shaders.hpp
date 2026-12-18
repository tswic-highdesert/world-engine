#pragma once
#include "octahedral_impostor.hpp"
#include "crown_brick_shaders.hpp"
#include "planet_hiz.hpp"
#include "planet_surface_shaders.hpp"
#include "planet_weather_shaders.hpp"

namespace planet::flora {
// A torus is private to a cube face and spacing. The immutable root is split
// into high and low parts once, then rebased against the double eye every draw.
inline const std::string cellGLSL = R"GLSL(
layout(local_size_x=8,local_size_y=8) in;
struct Plant { vec4 highSize; vec4 lowType; vec4 gradient; };
layout(std430,binding=0) buffer Nursery { Plant plants[]; };
uniform ivec2 firstCell, gridSize;
uniform int wrapMask, face, ring;
ivec2 cellID() { return firstCell + ivec2(gl_GlobalInvocationID.xy); }
int address(ivec2 p) { ivec2 q = p & wrapMask; return q.y*(wrapMask+1)+q.x; }
)GLSL" + crown::seedGLSL;

inline std::string foliagePlantSource(bool edited) {
  return "#version 460 core\n" + cellGLSL + faceFrameGLSL + fieldHostGLSL +
         unfoldGLSL(edited ? outpost::terrainGLSL()
                           : field::terrainFieldGLSL()) +
         unfoldGLSL(field::ecologyGLSL) + field::canyonShelfGLSL +
         R"GLSL(
layout(binding=5) uniform sampler2DArray climateMap;
uniform vec3 reefArchUp,reefArchRight,reefArchAhead;
layout(binding=6) uniform sampler2D waterways;
uniform int faceCells;
uniform vec2 gateExtent;
)GLSL" + surveyedBankGLSL +
         frozenSurveyGLSL + R"GLSL(
// The four coarser nurseries have finished planting before the carpet is
// seeded. Query immutable parents, even those outside the render frustum.
layout(std430,binding=1) readonly buffer Shrubs { Plant shrubs[]; };
layout(std430,binding=2) readonly buffer Mature { Plant mature[]; };
layout(std430,binding=3) readonly buffer Elders { Plant elders[]; };
layout(std430,binding=4) readonly buffer Giants { Plant giants[]; };
layout(std430,binding=5) readonly buffer Stones { vec4 stones[]; };
uniform int stoneCount;
uniform ivec4 parentWindow[4], parentMask, parentCells;
uniform float rootRadius[96]; // 32 sectors of each cooked root flare
vec3 plantAxis(vec3 up,float yaw) {
  vec3 side=normalize(abs(up.z)<.95?cross(up,vec3(0,0,1)):cross(up,vec3(1,0,0)));
  return side*cos(yaw)+cross(side,up)*sin(yaw);
}
// Distances to bark, the sheltered flank of deadwood and stone respectively.
// A negative distance excludes a child root, even in overlapping skirts.
vec3 skirtEdges(dvec2 chart,dvec3 site,vec3 up) {
  vec3 edge=vec3(1e4);
  for(int i=0;i<4;++i) {
    ivec2 center=ivec2(floor(chart*double(parentCells[i])));
    int reach=i<2?2:1;
    for(int y=-reach;y<=reach;++y) for(int x=-reach;x<=reach;++x) {
      ivec2 id=center+ivec2(x,y);
      if(any(lessThan(id,parentWindow[i].xy)) || any(greaterThanEqual(id,parentWindow[i].zw))) continue;
      ivec2 slot=id & parentMask[i]; int k=slot.y*(parentMask[i]+1)+slot.x;
      Plant p;
      if(i==0) p=shrubs[k]; else if(i==1) p=mature[k]; else if(i==2) p=elders[k]; else p=giants[k];
      float size=p.highSize.w;
      if(size<=0. || (i==0 && p.lowType.w!=6.)) continue;
      vec3 delta=vec3(site-dvec3(p.highSize.xyz))-p.lowType.xyz;
      uint parentSeed=cellSeed(id,i);
      float width=mix(.85,1.17,pick(parentSeed,12u));
      vec3 side=plantAxis(normalize(p.highSize.xyz),pick(parentSeed,11u)*6.2831853);
      vec2 xy=vec2(dot(delta,side),dot(delta,cross(side,up)));
      if(i==0) {
        // Capsule along the real log (the root plate is at the negative end).
        float lateral=xy.y-.035*size;
        float dist=length(vec2(max(abs(xy.x)-.82*size*width,0.),lateral));
        float gap=dist-.22*size*width;
        // Broken limbs grow from the root plate wider than the bole.
        gap=min(gap,length(xy-size*width*vec2(-.56,.03))-.37*size*width);
        float pole=dot(cross(side,up),vec3(0,0,up.z<0.?-1.:1.));
        if(lateral*pole<0.) gap+=1.5*smoothstep(.8,1.45,gap);
        edge.y=min(edge.y,gap);
      } else {
        int sector=int(floor(atan(xy.y,xy.x)*(32./6.2831853))) & 31;
        float bark=rootRadius[int(p.lowType.w)*32+sector]*size*width;
        edge.x=min(edge.x,length(xy)-bark);
      }
    }
  }
  for(int i=0;i<stoneCount;++i) {
    vec3 delta=vec3(site-dvec3(stones[i].xyz));
    edge.z=min(edge.z,length(delta-up*dot(delta,up))-stones[i].w);
  }
  return edge;
}
void main() {
  if(any(greaterThanEqual(ivec2(gl_GlobalInvocationID.xy),gridSize))) return;
  ivec2 cell=cellID(); int slot=address(cell); plants[slot].highSize.w=0.;
  uint seed=seedAt(cell);
  dvec2 uv=(dvec2(cell)+dvec2(.07+.86*pick(seed,1u),.07+.86*pick(seed,2u)))*(2.lf/double(faceCells))-1.lf;
  // Equiangular cube charts keep density bounded even at a three-face corner.
  dvec2 st=dvec2(tan(vec2(uv)*.78539816339));
  // Recover the sub-float displacement using the derivative of tan.
  dvec2 a=uv*.7853981633974483lf;
  dvec2 af=dvec2(vec2(uv)*.78539816339);
  st+=(1.lf+st*st)*(a-af);
  dvec3 q=dvec3(faceOrigin(face))+st.x*dvec3(faceAxisU(face))+st.y*dvec3(faceAxisV(face));
  dvec3 d=normalize(q); vec3 up=vec3(d);
  vec4 climate=textureLod(climateMap,vec3((vec2(st)*.5+.5)*(384./385.)+.5/385.,float(face)),0.);
  vec2 local=vec2(st)*planetRadius;
  bool survey=face==2 && max(abs(local.x),abs(local.y))<24000.;
  bool carpet=ring>=4, shrub=ring==0 || carpet;
  // The survey has its own communities. Elsewhere the climate atlas
  // controls suitability, including sheltered pockets on the arid margins.
  float wet=climate.g, dry=climate.b, belt=climate.a;
)GLSL" +
         (edited ? R"GLSL(  vec4 edit = outpostEcology(d);
  if(edit.x > .5) return;
  wet = clamp(wet + edit.y, 0., 1.);
)GLSL"
                 : "") +
         R"GLSL(  if(!survey && !shrub && dry>.60) return;

  if(dot(up,jungleAxis)>.9995) {
    vec2 p=vec2(dot(d,dvec3(jungleEast)),dot(d,dvec3(jungleNorth)))*planetRadius-vec2(2550.,5760.);
    if(all(lessThan(abs(vec2(dot(p,vec2(.96,.28)),dot(p,vec2(-.28,.96)))),gateExtent))) return;
  }
  // Rows 0-4 carry actual water elevations. Rows 5-7 reserve cave mouths.
  // Only emergent plants and bank debris may enter a water strip.
  vec2 bank=vec2(0.);
  if(survey) {
    if(frozenSurvey(local) ||
       (local.x>-4200. && local.x<-1200. && local.y>-12800. && local.y<-9500.)) return;
    bank=surveyedBank(waterways,local);
    float coord=(clamp((local.y+24576.)/49152.,0.,1.)*4096.+.5)/4097.;
    for(int row=5;row<8;++row) {
      vec4 cave=textureLod(waterways,vec2(coord,(float(row)+.5)/8.),0.);
      if(cave.w>.001 && local.x>cave.x && local.x<cave.y) return;
    }
    if(ring==5 && bank.x>230.) return;
  }
  // Sample the canonical field at the root and along orthogonal surface
  // tangents. The same sampling footprint follows this plant through all LODs.
  vec3 east=normalize(faceAxisU(face)-up*dot(up,faceAxisU(face)));
  vec3 north=cross(up,east);
  float stride=shrub?2.:5.;
  Ground land=ground(d,shrub?.8:2.);
  float h=land.h;
  // Leave two float ulps at the planetary radius around hard boundaries.
  // Even a reconstructed world position must clear the published waterline.
  bool marine=h<-.80 && !survey;
  bool highland=highlandStand(dot(up,mountainAxis),belt,h);
  bool bankSite=survey && bank.x<230.;
  float treeCeiling = worldTempBias != 0.0 ? 1449.875 + max(0.0, worldTempBias / 0.0065) : 1449.875;
  if(h>(highland?2540.:treeCeiling) || (marine && !shrub)) return;
  if(!marine && !bankSite && h<(shrub?-.80:2.125)) return;
  double stepAngle=double(stride/planetRadius);
  float sampleScale=shrub?.8:2.;
  float hE0=ground(normalize(d+dvec3(east)*stepAngle),sampleScale).h;
  float hE1=ground(normalize(d-dvec3(east)*stepAngle),sampleScale).h;
  float hN0=ground(normalize(d+dvec3(north)*stepAngle),sampleScale).h;
  float hN1=ground(normalize(d-dvec3(north)*stepAngle),sampleScale).h;
  vec2 slopes=vec2(max(abs(hE0-h),abs(hE1-h)),max(abs(hN0-h),abs(hN1-h)))/stride;
  precise vec2 signedGrade=vec2(hE0-hE1,hN0-hN1)/(2.*stride);
  float grade=length(slopes);
  if(!marine && grade>(highland?.76:shrub?.55:.42)) return;
  float shore=survey ? (bankSite?h-bank.y:1.e5) : h;
  if(bankSite && !shrub && shore<.25) return;
  if(survey && shore<-.48) return;
  if(survey && ring==5 && shore>6.) return;
  float groveNoise=.5+.5*lnoise(d*double(planetRadius),167.,0.,771u);
  float pockets=.5+.5*lnoise(d*double(planetRadius),54.,0.,1367u);
  float grove=smoothstep(.30,.62,.72*groveNoise+.28*pockets);
  float jungle=forestJungle(wet,h,land.overlay);
  float monsoon=monsoonStand(dot(up,jungleAxis),jungle);
  float temperate=forestTemperate(dry,belt,up.y,land.overlay);
  float density=forestDensity(temperate,jungle,grove,h);
  int species; float height;
  float r=pick(seed,3u), age=pick(seed,4u);
  if(marine) {
    float depth=-h;
    vec3 normal=normalize(up-east*signedGrade.x-north*signedGrade.y);
    EcoMarine m=evaluateMarine(up,normal,depth,grade,0.,land.cover.y,land.trait.y,land.trait.w,wet);
    float deposit=land.cover.w;
    if(ring==5 && depth>marineBands().z)
      deposit=land.trait.z*(.16+.84*noduleExposure(d*double(planetRadius),0.));
    EcoReef reef=evaluateReef(m,depth,grade,pockets,deposit);
    float colony=smoothstep(.18,.78,.4*groveNoise+.6*pockets);
    vec3 nearArch=vec3((d-dvec3(reefArchUp))*double(planetRadius));
    vec2 ledge=vec2(dot(nearArch,reefArchRight)-1.8,dot(nearArch,reefArchAhead)-15.6);
    // Dense foreground & mid-foreground swaying seagrass tufts and golden-brown
    // sea fans framing the sunlit golden-cream caustic sand corridor toward the arch.
    bool shelf=dot(up,reefArchUp)>.999 && ledge.y>-18.5 && ledge.y<-1.0 && abs(ledge.x+.2)<12.8;
    float aisle=sin(ledge.y*.36)*.65;
    float lane=smoothstep(1.35,3.4,abs(ledge.x+.1-aisle));
    float foreBand=1.-smoothstep(-12.8,-8.2,ledge.y);
    float tufts=shelf && ring==4?.5+.5*lnoise(d*double(planetRadius),3.4,0.,9137u):0.;
    // Mature stipes occupy the two hard outcrop rims. Colonies on the steep
    // flanks below them yield to fans and sponges. Keep the channel & Snell
    // cathedral sightline open so blazing shafts, fish shoal & ray read cleanly.
    vec3 kelpOffset=vec3((d-dvec3(.66148509lf,.74893549lf,.03915493lf))*double(planetRadius));
    float kelpKeep=1.;
    if(dot(kelpOffset,kelpOffset)<625.) {
      const vec3 kUp=normalize(vec3(.66148509,.74893549,.03915493));
      const vec3 kRight=normalize(cross(vec3(-.55,.63,.52),kUp));
      const vec3 kAhead=cross(kUp,kRight);
      float kx=dot(kelpOffset,kRight), kz=dot(kelpOffset,kAhead);
      float aisle=smoothstep(-1.0,.8,kx)*(1.-smoothstep(7.8,13.0,kx))*
                  smoothstep(1.8,4.2,kz)*(1.-smoothstep(18.0,23.5,kz));
      float sunGap=smoothstep(2.8,4.4,kx)*(1.-smoothstep(9.2,12.2,kx))*
                   smoothstep(4.5,6.8,kz)*(1.-smoothstep(16.0,20.0,kz));
      kelpKeep=mix(1.,.48,aisle)*mix(1.,.20,sunGap);
    }
    bool kelpRim=dot(kelpOffset,kelpOffset)<185. && land.cover.y>.72 && depth>25. && depth<39.;
    if(ring==0 && kelpRim && grade<1.75 && r<.46*kelpKeep) {
      species=18; height=min(60.,depth+.5)*mix(.85,1.,age);
    } else if(ring==4 && shelf && depth>1.5 && r<mix(.60,.78,foreBand)*smoothstep(.26,.66,tufts)*(.22+.78*lane)){
      if(pick(seed,57u)<.26 && ledge.y<-3.5) {
        species=20; height=mix(.36,.84,age);
      } else {
        species=17; height=mix(.56,1.42,age);
      }
    } else if(ring==0 && depth>4. && depth<16. && canyonShelf(up)>.5 && grade<1.35 &&
              r<.42*max(colony,land.cover.y) && m.hard>.45) {
      species=18; height=min(depth+.4,14.)*mix(.70,1.,age);
    } else if(grade>.8 && m.hard>.6 && (depth>25. || (canyonShelf(up)>.0 && depth>8.)) && depth<120. &&
              !(canyonShelf(up)>.20 && depth<26.) &&
              dot(kelpOffset,kelpOffset)>=64. &&
              (ring==0 || ring==4) && pick(seed,42u)<(ring==0?.55:.46)*(.35+.65*colony)) {
      species=pick(seed,49u)<.24?20:21;
      height=(ring==0?mix(.8,2.5,age):mix(.18,.52,age));
    } else if(ring==0 && r<reef.kelp*(.18+.55*colony)*kelpKeep){
      // Macrocystis needs exposed stone to anchor in the sediment channel,
      // and stays off the deep cobalt drop-off below the canyon lip.
      if(canyonShelf(up)>.20 && depth>14.) return;
      if(dot(kelpOffset,kelpOffset)<16. && land.cover.x>.80 && land.cover.y<.18) return;
      species=18;
      // The tallest mature holdfasts reach the surface at the lit edge.
      float crown=min(60.,depth+.6)*smoothstep(.45,.92,age);
      height=max(crown,reef.canopyHeight*mix(.78,1.,age));
    } else if(ring==0 && pick(seed,12u)<reef.sponge*.68 &&
              dot(kelpOffset,kelpOffset)>=64. && !(canyonShelf(up)>.20 && depth<24.)){
      species=21; height=mix(.63,2.2,age);
    } else if(ring==0 && r<reef.reef*(.31+.54*colony)){
      species=pick(seed,6u)<.57?19:20; height=mix(.72,2.71,age);
    } else if(ring==4 && r<reef.seagrass*(.32+.68*colony)*smoothstep(1.,1.8,depth)){
      species=17; height=mix(.48,1.18,age);
    } else if(ring==4 && pick(seed,12u)<reef.reef*.34){
      species=pick(seed,8u)<.58?20:19; height=mix(.23,.93,age);
    } else if(depth<=120.) {
      return; // The shelf and twilight nurseries end with the reef guilds above.
    } else if(ring==4 && r<reef.vent*(.12+.64*colony)){
      species=pick(seed,6u)<(m.heat>.10?1.0:mix(.78,.98,m.heat))?22:23; height=mix(.30,.82,age);
    } else if(ring==5 && r<reef.nodule*.90){
      float nodulePatch=.5+.5*lnoise(d*double(planetRadius),4.8,0.,1811u);
      if(r>=reef.nodule*mix(.085,.90,smoothstep(.29,.61,nodulePatch))) return;
      species=25; height=mix(.26,.85,age);
    } else if(ring==0 && r<reef.ooze*(.068+.14*colony)){
      // Keep the surveyed ocean-trench hero foreground clear of stray procedural
      // funnel sponges / mid-trail sea pens so hero Tripo specimens read cleanly.
      vec3 trenchDelta=vec3((d-dvec3(-.610207893lf,.374789065lf,-.697982438lf))*double(planetRadius));
      if(dot(trenchDelta,trenchDelta)<225.) return;
      species=pick(seed,6u)<.60?24:23; height=mix(.51,1.24,age);
    } else return;
    if(species>=22) height=min(height,(depth-120.)*.75);
  } else if(shrub && shore<12. && shore>=(survey?-.48:-.80) && (survey || dry<.65)) {
    vec3 bankNormal=normalize(up-east*signedGrade.x-north*signedGrade.y);
    EcoSoil soil=evaluateSoil(up,bankNormal,h,grade,0.,wet,dry,belt,-shore);
)GLSL" +
         (edited ? R"GLSL(    soil.depth = max(0., soil.depth + edit.z);
    soil.scree = clamp(soil.scree + edit.w, 0., 1.);
)GLSL"
                 : "") +
         R"GLSL(    EcoBiome habitat=evaluateBiome(soil,h,grade,-shore,dry,groveNoise,pockets);
    float clumps=.5+.5*lnoise(d*double(planetRadius),9.,0.,6827u);
    float heroCoastGuard = step(dot(up, vec3(.661295438, .749249692, .036238696)), .99998);
    float calmEstuary=!survey ? heroCoastGuard*smoothstep(.24,.54,habitat.riparian)*
                                max(smoothstep(.04,.16,land.cover.w),
                                    smoothstep(.45,.72,wet)*(1.-smoothstep(.08,.24,belt)))*
                                (1.-smoothstep(.16,.40,belt))*
                                (1.-smoothstep(.16,.42,land.cover.y)) : 0.;
    float fringe=(1.-smoothstep(2.,12.,shore))*
                 smoothstep(survey || calmEstuary<.25 ? -.49 : -.82,-.12,shore);
    float marsh=survey ? 1.-smoothstep(2.,6.,shore) : calmEstuary*(1.-smoothstep(1.5,5.5,shore));
    float cover=fringe*max(.28+.72*habitat.riparian,.94*marsh)*
                (.26+.74*smoothstep(.20,.70,clumps));
    if(r>cover || grade>.48) return;
    float guild=pick(seed,6u);
    if(!survey && shore<2.2) {
      if(calmEstuary>.25 && ring!=5) {
        // Calm planetary estuary / delta flats: emergent sedges, reeds & riparian foliage.
        if(shore<-.22) {
          species=guild<.80?4:13;
          height=mix(.50,1.25,age)*mix(.82,1.28,clumps);
        } else {
          species=guild<.56?4:guild<.78?9:guild<.92?15:13;
          height=mix(.58,1.55,age)*mix(.80,1.36,clumps);
        }
      } else {
        // Exposed coastal strand swash deposits shingle, kelp wrack & driftwood
        // (keep hero ocean-coast-surf active breaking surf free of stray upright sticks).
        if(shore<-.48 || (heroCoastGuard < .5 && shore < 1.8)) return;
        species=guild<.79?13:guild<.94?12:16;
        height=mix(.24,.86,age);
      }
    } else if(ring==5) {
      species=guild<.55?13:guild<.86?12:16;
      height=mix(.33,1.2,age);
    } else {
      // On the Brackwater estuary survey favor lush spiky green sedges (species 4)
      // over tall orange-tipped marsh weeds so shoreline banks match dense sedge grass.
      if (survey && marsh > .15) {
        if (shore < -.24) return;
        species = guild < .92 ? 4 : 13;
        height = mix(.58, 1.32, age) * mix(.84, 1.34, clumps);
      } else {
        species=guild<.47?4:guild<.73?9:guild<.90?15:13;
        height=mix(.65,1.85,age)*mix(.76,1.45,clumps);
        if (species==4 || species==15) height*=1.+.70*marsh;
      }
    }
  } else if(highland) {
    // Coarse cells carry shrubs and wind-pruned trees; the two ground rings
    // fill lee pockets with sedges and expose loose boulders up the moraine.
    vec3 normal=normalize(up-east*signedGrade.x-north*signedGrade.y);
    EcoSoil soil=evaluateSoil(up,normal,h,grade,land.trait.w,wet,dry,belt,-h);
)GLSL" +
         (edited ? R"GLSL(    soil.depth = max(0., soil.depth + edit.z);
    soil.scree = clamp(soil.scree + edit.w, 0., 1.);
)GLSL"
                 : "") +
         R"GLSL(    EcoBiome habitat=evaluateBiome(soil,h,grade,-h,dry,groveNoise,pockets);
    float lee=dot(normal,windMain);
    float treeline=smoothstep(380.,780.,h)*(1.-smoothstep(1240.,1700.,h));
    float apron=clamp(max(habitat.talus,land.trait.x)+.40*habitat.montane,0.,1.);
    if(ring==0 && r<.38*treeline*smoothstep(-.12,.27,lee)*grove) {
      species=26; height=mix(1.1,3.7,age)*(1.-.42*apron);
    } else if(ring==0 && r<.12+.23*pockets+.14*apron) {
      species=27; height=mix(.28,.88,age);
    } else if(ring==4 && r<(.13+.33*soil.moisture)*(1.-.7*apron)*pockets) {
      species=28; height=mix(.32,.87,age);
    } else if(ring==5 && r<.045+.34*apron) {
      species=29; height=mix(.34,1.26,age);
    } else return;
  } else if(carpet) {
    if(shore<4. || grade>.46) return;
    vec3 edge=skirtEdges((uv+1.lf)*.5lf,d*(double(planetRadius)+double(h)),up);
    if(min(edge.x,min(edge.y,edge.z))<(ring==5?.12:.48)) return;
    float wood=min(edge.x,edge.y);
    float skirt=1.-smoothstep(.72,edge.y<edge.x?1.85:3.4,wood);
    float stone=1.-smoothstep(.55,2.2,edge.z);
    float forest=max(jungle,temperate*smoothstep(.35,.72,grove));
    float density=smoothstep(.24,.72,forest)*(.68+.30*pockets);
)GLSL" +
         (edited
              ? R"GLSL(    // Moist, deepened shoulders recruit groundcover from the same seed bank.
    density = clamp(density + edit.y + .25*edit.z + (ring==5?.28:-.08)*edit.w, 0., 1.);
)GLSL"
              : "") +
         R"GLSL(    if((dry>.54 || forest<.28) && stone<=0.) return;
    if(r>max(stone*.86,mix(density,.97,skirt))) return;
    float guild=pick(seed,6u);
    species=guild<.43?8:guild<.87?9:10;
    if(pick(seed,9u)<skirt) {
      species=guild<.24?7:guild<(edge.y<edge.x?.88:.61)?8:10;
    } else if(pick(seed,10u)<stone) species=guild<.64 && dry<.48?9:11;
    height=mix(.65,1.24,age);
    // Leave room for a spreading crown or stem bases as well as its pivot.
    height=min(height,1.15*min(wood,edge.z));
    if (ring==5) {
      // Several twigs and folded leaves share each drift anchor. More cobbles
      // collect near the edge of larger stones, more moss on the root skirt.
      float bank=.20+.10*skirt+.08*pockets;
      float gravel=bank+.15+.20*stone;
      species=guild<bank?12:guild<gravel?13:guild<.86?14:guild<.982?15:16;
      height=mix(.44,1.40,age);
      if(species==13) height*=.52+.34*pick(seed,16u);
      // Most shields are juveniles. Sheltered rock margins support tall crowns.
      if(species==15) height=.28+(.48+.96*stone)*age*age;
      if(species==16) height=1.07+.89*age;
      height=min(height,2.2*min(wood,edge.z));
    } else if(species>=8 && species<=10) {
      height*=mix(.46,.83,pick(seed,17u));
    }
  } else if(!shrub) {
    // Long-lived trees occupy gaps between dense younger cohorts.
    if(!survey && !treeSite(shore,grade,dry,survey)) return;
    density=cohortDensity(density,jungle,pockets,ring);
    float recruitment=smoothstep(3.,13.,shore);
    if(bankSite) recruitment=max(recruitment,.81*smoothstep(.25,1.5,shore));
    bool sapling=r>density*recruitment;
    density=treeOccupancy(density,pockets,grove,monsoon,ring);
    if(r>density*recruitment) return;
    float guild=pick(seed,5u);
    species=guild<.46?0:guild<.46+mix(.12,.26,jungle)?1:2;
    height=forestTreeHeight(jungle,grove,age,monsoon,sapling,ring);
  } else {
    // Dry salt pans and brine pools stay barren mineral crust.
    if(!survey && dry>.30 && land.cover.z>.12) return;
    bool desert=!survey && dry>.55;
    if(desert) {
      if(land.cover.x>.52 || r>.15*grove || grade>.19 || shore>650.) return;
      // Rising ground on opposite sides identifies a swale regardless of
      // its compass bearing. Examine the surrounding dune, not the ripples.
      float basin=0.;
      for(int i=0;i<4;++i) {
        vec3 around=i<2?east:north;
        double span=double((i%2==0?36.:-36.)/planetRadius);
        basin+=ground(normalize(d+dvec3(around)*span),2.).h-h;
      }
      if(basin<.4) return;
      species=5;
    } else {
      if(r>max(.22+.75*grove+.25*monsoon*(1.-grove),(1.-smoothstep(.8,11.,shore))*.83)) return;
      float guild=pick(seed,6u);
      species=shore<8. || guild<.20+.37*(1.-grove)?4:guild>.966?6:guild>mix(.63,.51,jungle)?7:3;
      if(species==3 && shore<2.) return;
    }
    height=species==6?mix(2.,5.,age):(species==3 || species==7)?mix(.48,2.05,age):mix(.34,1.05,age);
    if(species==3 || species==7) height*=1.+monsoon*.55*age*age;
  }
  precise dvec3 root=d*(double(planetRadius)+double(h));
  precise vec3 hi=vec3(root);
  precise dvec3 residual=root-dvec3(hi);
  precise vec3 grad=east*signedGrade.x+north*signedGrade.y;
  plants[slot]=Plant(vec4(hi,height),vec4(vec3(residual),float(species)),
                     vec4(grad,marine?-h:h));
}
)GLSL";
}
inline const std::string plantSource = foliagePlantSource(false);

// Main and light frusta have independent bins. A tree behind the pilot
// can still shade the bank ahead. Caster LOD is limited by map texel size.
constexpr int groundKinds = 27, farCrownBin = 12 + 2 * groundKinds,
              meshCount = farCrownBin + 3;
inline const std::string indirectGLSL =
    "const int groundKinds=" + std::to_string(groundKinds) +
    ",meshCount=" + std::to_string(meshCount) + ";\n" + R"GLSL(
struct Draw { uint count, instances, firstIndex, baseVertex, firstInstance; };
layout(std430,binding=1) buffer Commands { Draw draws[]; };
struct Instance { vec4 rootSize; vec4 orient; vec4 variation; vec4 breeze; vec4 terrain; vec4 brush; uvec4 seasonPacked; vec4 extra; };
layout(std430,binding=2) buffer Instances { Instance living[]; };
layout(std430,binding=3) buffer References { uvec2 refs[]; };
)GLSL";

// Horizontal axes belong to a planet tangent chart. All float inputs are
// camera relative. Cell centres stay on a 25 cm lattice as the eye moves.
inline const std::string wakeChartGLSL = R"GLSL(
uniform vec3 wakeEast,wakeNorth;
uniform vec2 wakeEye;
vec2 chartVector(vec3 v) { return vec2(dot(v,wakeEast),dot(v,wakeNorth)); }
vec4 chartWake(sampler2D field,vec2 uv) {
  vec2 edge=abs(2.*uv-1.);
  float rim=max(edge.x,edge.y);
  if(rim>=1.) return vec4(0);
  vec4 w=textureLod(field,uv,0.);
  w.xyz*=1.-smoothstep(.91,.995,rim);
  return w;
}
)GLSL";

inline const std::string wakeCompute =
    "#version 460 core\n" + wakeChartGLSL + R"GLSL(
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform sampler2D history;
layout(rgba16f,binding=0) writeonly uniform image2D nextWake;
struct Body { vec4 endRadius,startHeight,velocityPulse; ivec4 identity; };
layout(std140,binding=2) uniform Interactors { Body bodies[240]; };
uniform int bodyCount;
uniform vec2 previousOffset,oldEast,oldNorth;
uniform float elapsed;
uniform bool keepHistory;
void main() {
  ivec2 cell=ivec2(gl_GlobalInvocationID.xy);
  vec2 m=(vec2(cell)+.5-128.)*.25;
  vec2 previous=(previousOffset+oldEast*m.x+oldNorth*m.y)/64.+.5;
  vec4 w=vec4(0);
  if(keepHistory && all(greaterThanEqual(previous,vec2(0))) && all(lessThan(previous,vec2(1)))) {
    w=textureLod(history,previous,0.);
    w.xy=vec2(dot(oldEast,w.xy),dot(oldNorth,w.xy));
    if(any(notEqual(w.xyz,vec3(0)))) w.w+=elapsed;
    if(w.w>=12.) w=vec4(0);
  }
  float strongest=0.;
  vec4 stamp=vec4(0);
  for(int i=0;i<bodyCount;++i) {
    Body b=bodies[i];
    vec2 a=chartVector(b.startHeight.xyz)+wakeEye, z=chartVector(b.endRadius.xyz)+wakeEye;
    vec2 travel=z-a;
    float t=clamp(dot(m-a,travel)/max(dot(travel,travel),.000001),0.,1.);
    vec2 away=m-mix(a,z,t);
    vec2 slip=chartVector(b.velocityPulse.xyz);
    float speed=length(slip);
    // Reach includes plant margins and the pressure wave around a moving hull.
    float reach=b.endRadius.w+.38+min(speed*.045,.36)+.13*b.startHeight.w;
    float contact=1.-smoothstep(.16*reach,reach,length(away));
    if(contact<=strongest) continue;
    strongest=contact;
    vec2 dir=away/max(.10,length(away)) + (.20+.38*smoothstep(0.,5.,speed))*slip/max(.3,speed);
    float impact=clamp(.13*speed+b.velocityPulse.w,0.,1.);
    if(b.identity.x==3) impact=max(impact,.12*min(speed,2.)); // scout downwash
    stamp=vec4(contact*dir/max(.65,length(dir)),contact*impact,0.);
  }
  // The strongest recent deflection carries through the trailing rim of a
  // capsule. A stationary body holds the leaves open without renewing shake.
  float residual=length(w.xy)*exp(-.60*w.w);
  if(strongest>0. && (length(stamp.xy)>=residual-.012 || stamp.z>max(.04,w.z*exp(-3.*w.w))))
    w=stamp;
  imageStore(nextWake,cell,w);
}
)GLSL";

// Ground mesh indices are shared by the detailed and reduced meshes.
// 3/13 deadwood, 8 scree, 9 moss and 10 cobbles have no flexible tissue.
// On trees only crown leaves (tissue 1) respond. Bark, capsules and bracts
// stay rigid so nothing parts from the twig that carries it.
inline const std::string responseGLSL = R"GLSL(
int responseProfile(int kind,float tissue) {
  if(tissue==16. || tissue==14.) return 0;
  if(kind<0) return tissue==1.?3:0;
  if(kind==0 || kind==4) return 1;               // rosettes, pinnate ferns
  if(kind==1 || kind==6) return 2;               // reeds, forest grasses
  if(kind==2 || kind==12) return 3;              // stiff scrub, stout peltate stalks
  if(kind==5) return 4;                          // touch-sensitive creeping sorrel
  if(kind==7 || kind==11) return 5;              // fallen leaf and twig drifts
  return 0;
}
vec3 brushOffset(int profile,vec3 point,vec4 w,float phase) {
  if(profile==0 || dot(w.xyz,w.xyz)<.000001) return vec3(0);
  float age=w.w;
  float spring=exp(-.54*age)*(.29+.71*cos(4.8*age));
  float rustle=w.z*exp(-2.7*age);
  vec2 push=w.xy, side=vec2(-push.y,push.x);
  // Weight by height above the undeformed root plane so adjacent leaflet
  // strips and their common petiole deform together, including at LOD seams.
  float h=max(0.,point.y);
  float lever=smoothstep(.018,.56,h);
  vec3 off=vec3(0);
  if(profile==1) {
    off.xz=push*(.86*lever*spring);
    off.y=-.32*h*length(push)*max(0.,spring);
  } else if(profile==2) {
    float whip=sin(phase+25.*age+7.*h);
    off.xz=lever*(1.25*push*exp(-.90*age)+side*(.43*rustle*whip));
    off.y=-.53*lever*h*length(push)*exp(-1.1*age);
  } else if(profile==3) {
    float shake=sin(phase+36.*age+2.4*h);
    off.xz=lever*(.17*push*spring+.24*side*(rustle*shake));
  } else if(profile==4) {
    float fold=min(1.,length(push))*exp(-.38*age)*smoothstep(.003,.14,h);
    off.xz=-.68*point.xz*fold;
    off.y=-.78*h*fold;
  } else {
    off.xz=.07*push*rustle;
    off.y=.024*rustle*exp(-3.*age);
  }
  return off;
}
)GLSL";

inline const std::string pollenBlock = R"GLSL(
struct Puff { vec4 rootSize; vec4 upAge; vec4 sideEnergy; };
layout(std430,binding=6) buffer Pollen { uint vertexCount,puffCount,first,base,reservations; Puff puffs[256]; };
)GLSL";
inline const std::string pollenVertex =
    "#version 460 core\n" + pollenBlock + R"GLSL(
uniform mat4 vp;
uniform vec3 right,up,sun;
out vec2 disc;
out float glow;
out vec3 motePosition;
void main() {
  Puff p=puffs[gl_InstanceID];
  int corner=gl_VertexID%6;
  float a=p.upAge.w,seed=float(gl_VertexID/6)+p.sideEnergy.x*31.;
  vec3 normal=p.upAge.xyz,side=p.sideEnergy.xyz,front=cross(normal,side);
  float angle=seed*2.39996;
  vec3 radial=side*cos(angle)+front*sin(angle);
  vec3 pos=p.rootSize.xyz+p.rootSize.w*(normal*.61+.19*radial)
          +radial*(.05+.39*a)+normal*(a*(.6-.26*a)+.09*sin(seed));
  disc=vec2((corner==1 || corner==2 || corner==4)?1.:-1.,
            (corner==2 || corner>=4)?1.:-1.);
  motePosition=pos;
  float r=.005+.004*fract(seed*.726);
  gl_Position=vp*vec4(pos+r*(right*disc.x+up*disc.y),1);
  glow=p.sideEnergy.w*(1.-smoothstep(.25,.95,a))*(.30+.70*max(0.,dot(normal,sun)));
}
)GLSL";
inline const std::string pollenFragment =
    std::string("#version 460 core\n") + shadowGLSL + R"GLSL(
uniform vec3 sun;
uniform float monsoon;
in vec3 motePosition;
in vec2 disc;
in float glow;
out vec4 color;
void main() {
  float x=1.-dot(disc,disc);
  if(x<=0.) discard;
  float coverage;
  float lit=csmShadow(motePosition,sun,sun,coverage);
  float forward=pow(max(dot(normalize(motePosition),sun),0.),5.);
  color=vec4(vec3(1.6,1.23,.58)*glow*x*mix(.18,1.,lit)*
             (1.+monsoon*lit*forward)*(1.-monsoon*smoothstep(10.,24.,length(motePosition))),0.);
}
)GLSL";

inline const std::string treeBinsGLSL =
    hiz::testGLSL + hiz::rescueGLSL + R"GLSL(
uniform float focalPixels;
// Per-species occlusion spheres from MeshBuilder::plantBounds, in specimen
// units. Entries 17-19 hold the tree crown cards. Returns the radius in
// metres and the centre height above the root.
uniform vec4 plantBounds[40];
float boundAt(int entry,float size,float lean,float grade,out float centre) {
  vec4 a=plantBounds[2*entry];
  centre=a.x;
  return mix(a.y,a.z,lean/.176)+a.w*grade;
}
float plantSphere(int kind,float size,float lean,float grade,float load,
                  float wake,bool detailed,bool cards,out float centre) {
  float r=0.;
  centre=plantBounds[2*kind].x;
  if(detailed || kind>=3) r=boundAt(kind,size,lean,grade,centre);
  if(kind<3) {
    if(cards) {
      // Enclose the card sphere in one about the chosen centre.
      float c;
      float rc=boundAt(17+kind,size,lean,grade,c);
      if(!detailed) centre=c;
      r=max(r,rc+abs(c-centre));
    }
    if(detailed) {
      // Buttress roots keep a metre-scale reach on small and tall trees.
      vec4 b=plantBounds[2*kind+1];
      float ratio=clamp(size,14.,26.)/size;
      float across=1.17*(ratio*b.x+b.y)+lean*ratio*b.z;
      r=max(r,length(vec2(across,centre+ratio*b.z))+grade*across+.02);
    }
  }
  // Leaf flutter, card bend and branch sway scale with the wind load.
  r+=(kind<3?.22:.45)*load;
  centre*=size;
  return r*size+wake;
}
void appendPlant(int pass,int mesh,uint root,float fade) {
  // First three slots hold the three crown atlases. Keep the remaining
  // detailed meshes together so their draws carry no atlas interpolants.
  // Detailed trees are ordered by LOD so colour passes draw front to back.
  int slot=mesh>=12?mesh:mesh%4==3?mesh/4:3+3*(mesh%4)+mesh/4;
  uint bin=uint(pass*meshCount+slot);
  uint dest=draws[bin].firstInstance+atomicAdd(draws[bin].instances,1u);
  refs[dest]=uvec2(root,floatBitsToUint(fade));
}
int meshFor(int kind,int lod) { if(lod==4) return meshCount-3+kind; return kind<3?kind*4+lod:9+kind+groundKinds*min(lod,1); }
void appendGround(int pass,int kind,uint root,float distance) {
  vec2 transition=kind>=8?vec2(12.,21.):vec2(27.,42.);
  if(distance>transition.x && distance<transition.y) {
    float f=smoothstep(transition.x,transition.y,distance);
    appendPlant(pass,meshFor(kind,0),root,1.-f);
    appendPlant(pass,meshFor(kind,1),root,-f);
  } else appendPlant(pass,meshFor(kind,int(distance>=transition.y)),root,1.);
}

vec3 treeLimits(float size) {
  float scale=clamp(size/28.,.44,1.);
  return vec3(34.*scale,82.*scale,120.+128.*scale+840.*smoothstep(37.,51.,size));
}
int treeLod(float d,vec3 limits) {
  return d<limits.x?0:d<limits.y?1:d<limits.z?2:3;
}
void appendTree(int pass,int kind,uint root,float size,float distance,float z,int lod,vec3 limits) {
  for(int i=0;i<3;++i) {
    float ratio=distance/limits[i];
    if(ratio>.9 && ratio<1.1) {
      float f=smoothstep(.9,1.1,ratio);
      appendPlant(pass,meshFor(kind,i),root,1.-f);
      appendPlant(pass,meshFor(kind,i+1),root,-f);
      return;
    }
  }
  if(lod==3 && focalPixels>0.) {
    float pixels=crownPixels(size,focalPixels,z);
    // Keep layered parallax until the whole crown fits the single-slab bin.
    if(pixels<4.5) {
      float f=1.-smoothstep(3.5,4.5,pixels);
      if(f<1.) appendPlant(pass,meshFor(kind,3),root,1.-f);
      appendPlant(pass,meshFor(kind,4),root,-f);
      if(countStats) atomicAdd(farCrowns,1u);
      return;
    }
  }
  appendPlant(pass,meshFor(kind,lod),root,1.);
}
)GLSL";
inline const std::string rescueSource =
    "#version 460 core\n" + indirectGLSL + treeBinsGLSL + R"GLSL(
layout(local_size_x=64) in;
uniform vec3 ahead;
uniform float wakeMargin;
void main() {
  uint i=gl_GlobalInvocationID.x;
  if(i>=rescueCount) return;
  uint packedRoot=rescueRoots[i], root=packedRoot>>5;
  int kind=int(packedRoot&31u);
  Instance inst=living[root];
  float size=inst.rootSize.w, d=length(inst.rootSize.xyz), lift;
  vec3 limits=treeLimits(size);
  float radius=plantSphere(kind,size,inst.terrain.z,length(inst.terrain.xy),
                           length(inst.breeze.xy),kind<3?wakeMargin:0.,
                           d<1.1*limits.z,d>.9*limits.z,lift);
  if(hizOccluded(inst.rootSize.xyz+inst.variation.xyz*lift,radius)) return;
  if(kind<3) {
    float z=dot(inst.rootSize.xyz+inst.variation.xyz*(.52*size),ahead);
    appendTree(4,kind,root,size,d,z,treeLod(d,limits),limits);
  } else appendGround(4,kind,root,d);
  if(countStats) atomicAdd(rescued,1u);
}
)GLSL";

inline const std::string cullSource =
    "#version 460 core\n" + cellGLSL + indirectGLSL + treeBinsGLSL +
    voxelVolumesGLSL + field::canyonShelfGLSL + field::oceanCurrentGLSL + canopyWindGLSL + "\n#define CULL_CLIMATE\n" + seasonGridGLSL + snowGLSL + wakeChartGLSL +
    responseGLSL + pollenBlock + R"GLSL(
layout(binding=0) uniform sampler2D wakeMap;
uniform bool hasWake;
layout(binding=10) uniform sampler2D clearingMask;
uniform bool hasClearings,clearEveryKind;
uniform vec3 clearingCenter,clearingEast,clearingNorth,grovePoolRel;
uniform vec4 fixtureClear;
uniform vec4 woodlandClear; // xyz = camera-relative stand center, w = clear radius (0 outside woodland)
uniform vec4 riparianClear;
uniform int marineGrid;
uniform float marinePhase;
uniform vec3 marineWind;
uniform vec3 marineEye,marineEast,marineNorth;
uniform float marineExtent;
uniform vec4 marineAxis;
layout(binding=27) uniform sampler2D shelfStage;
layout(binding=28) uniform sampler2D shelfMotion;
layout(binding=29) uniform sampler2D gridStage;
uniform dvec3 eye;
uniform vec3 ahead, rightDir, upDir;
uniform vec2 tangent;
uniform vec3 shadowTexel;
uniform vec3 monsoonAxis;
uniform float plantMaxY[3 + groundKinds];
uniform int sunLayers,weatherLayers;
uniform mat4 lightVP[3];
uniform float reach;
uniform int plantOffset;
void main() {
  ivec2 job=ivec2(gl_GlobalInvocationID.xy);
  if(any(greaterThanEqual(job,gridSize))) return;
  ivec2 cell=cellID(); Plant p=plants[address(cell)];
  if(p.highSize.w<=0.) return;
  vec3 rel=vec3((dvec3(p.highSize.xyz)-eye)+dvec3(p.lowType.xyz));
  float distance=length(rel), size=p.highSize.w;
  if(distance>=reach || (voxelCount>0 && voxelSkin(rel))) return;
  int kind=int(p.lowType.w); bool tree=kind<3;
  if(fixtureClear.w>0. && tree && length(rel-fixtureClear.xyz)<fixtureClear.w) return;
  if(woodlandClear.w>0. && length(rel-woodlandClear.xyz)<woodlandClear.w) {
    // Clear generic Vault trees and generic low-poly floor flora inside our real-foliage Northern Woodland stand!
    if(tree || kind==3 || kind==4 || kind==6 || kind==7 || kind==8 || kind==9 || kind==10 || kind==12 || kind==14 || kind==15 || kind==16)
      return;
  }
  if(riparianClear.w>0. && length(rel-riparianClear.xyz)<riparianClear.w) {
    // Clear generic Vault trees and generic low-poly marsh weeds inside our real-foliage Riparian/Coast stands.
    if(tree || (kind!=4 && kind<17)) return;
  }
  uint seed=seedAt(cell);
  if(hasClearings && !tree && kind<16 && kind!=6 && kind!=11 && kind!=13 && distance<180.) {
    vec3 delta=rel-grovePoolRel;
    vec2 bank=vec2(dot(delta,clearingEast),dot(delta,clearingNorth))*vec2(.43,.61);
    if(dot(bank,bank)<1.) return;
  }
  if(hasClearings && !tree && (clearEveryKind || kind<=7 || kind==15 || kind==16) && distance<180.) {
    vec3 delta=rel-clearingCenter;
    vec2 uv=vec2(dot(delta,clearingEast),dot(delta,clearingNorth))/vec2(textureSize(clearingMask,0))+.5;
    float clearVal=textureLod(clearingMask,uv,0.).r;
    if(clearEveryKind && kind==4 && clearVal<.992) clearVal*=.24;
    if(clearVal>pick(seed,81u)) return;
  }
  vec3 radial=normalize(p.highSize.xyz);
  // Re-evaluate retained roots after every season change, including seeks.
  bool aquatic=kind>=17 && kind<=25;
  SeasonPair sp=SeasonPair(vec4(0),vec4(0,0,1,0));
  bool haveSeason=false;
  if(!aquatic && kind!=29) {
    sp=sampleSeasonGrid(radial);
    haveSeason=true;
    if(snowSupply(p.gradient.w,standingSnowLine(sp.climate))>.35) return;
  }
  vec3 center=rel+radial*(.52*size);
  float bound=(tree?1.65:1.7)*size;
  // Colour visibility and occlusion use the measured mesh sphere. Shadow
  // casters keep the original generous bound.
  float lean=tree?mix(.035,.176,pick(seed,14u)):0.;
  float gust=passingGust(rel);
  vec3 sphere=center;
  float tight=bound;
  vec3 casterSphere=center;
  float casterBound=bound;
  if(kind<17) {
    vec3 grade=p.gradient.xyz-radial*dot(p.gradient.xyz,radial);
    float gradeLen=length(grade);
    float wakePad=tree && hasWake && distance<85.?.6:0.;
    float lift;
    // Detailed meshes and crown cards overlap across the far LOD band.
    float far=treeLimits(size).z;
    tight=plantSphere(kind,size,lean,gradeLen,gust,wakePad,
                      distance<1.1*far,distance>.9*far,lift);
    sphere=rel+radial*lift;
    if(!tree) {
      casterSphere=sphere;
      casterBound=tight;
    }
  }
  float z=dot(sphere,ahead);
  bool visible=z+tight>0. && all(lessThan(abs(vec2(dot(sphere,rightDir),dot(sphere,upDir))),
      max(z,0.)*tangent+tight*sqrt(1.+tangent*tangent)));
  vec2 uv=(wakeEye+chartVector(rel))/64.+.5;
  vec4 brush=vec4(0);
  if(hasWake && !tree && kind<17 && distance<54. && responseProfile(kind-3,4.)!=0) {
    brush=chartWake(wakeMap,uv);
    // A runner can clip the tips of a metre-wide frond without passing
    // over its root cell. Gather the outer crown at the plant's own scale.
    if(size>.7 && (kind<=7 || kind==15)) {
      const vec2 rim[4]=vec2[](vec2(1,0),vec2(-1,0),vec2(0,1),vec2(0,-1));
      float weight=length(brush.xy)*exp(-.54*brush.w);
      vec4 sum=brush*weight;
      for(int j=0;j<4;++j) {
        vec4 outer=chartWake(wakeMap,uv+rim[j]*(.56*size/64.));
        outer.xyz*=.70;
        float hit=length(outer.xy)*exp(-.54*outer.w);
        sum+=outer*hit;
        weight+=hit;
      }
      if(weight>.00001) brush=sum/weight;
    }
  }
  bool disturbed=dot(brush.xyz,brush.xyz)>.000001;
  int mask=visible?1:0;
  for(int i=0;i<3;++i) if((weatherLayers & (1<<i))!=0){
    float cell=i==0?.5:i==1?4.:32.;
    if(size>.5*cell && distance<200.*cell+bound)mask|=2<<i;
  }
  float casterHeight=size*plantMaxY[kind];
  if(kind==12) {
    float monsoon=smoothstep(.998,.9997,dot(radial,monsoonAxis));
    casterHeight*=mix(1.,.44+.33*pick(seed,12u),monsoon);
  }
  bool coveredByC0=false;
  if(!tree && (sunLayers & 2)!=0) {
    vec3 clip0=(lightVP[0]*vec4(casterSphere,1.)).xyz;
    float r0=1024.*shadowTexel[0];
    float d0=2.6*r0+800.;
    float pXY0=casterBound/r0;
    float pZ0=casterBound/d0;
    coveredByC0=max(abs(clip0.x),abs(clip0.y))+pXY0<.76 &&
                clip0.z>pZ0 && clip0.z+pZ0<.84;
  }
  for(int i=0;i<2;++i) if((sunLayers & (1<<i))!=0) {
    if(i==1 && coveredByC0) continue;
    // Receivers step off their surface by >= 0.9*texel normal + 0.6*texel sun
    // (>= 1.5*texel vertically at typical angles), so shorter plants shade nothing.
    if(!tree && !disturbed && casterHeight<1.55*shadowTexel[i]) continue;
    vec3 clip=(lightVP[i]*vec4(casterSphere,1.)).xyz;
    float r=1024.*shadowTexel[i];
    float depthSpan=2.6*r+800.;
    float padXY=casterBound/r;
    float padZ=casterBound/depthSpan;
    if(max(abs(clip.x),abs(clip.y))<1.+padXY && clip.z<1.+padZ && clip.z>-1.-padXY) mask|=2<<i;
  }
  if(mask==0) return;
  float opacity=1.-smoothstep(.75*reach,reach,distance);
  float yaw=pick(seed,11u)*6.2831853;
  vec3 side=normalize(abs(radial.z)<.95?cross(radial,vec3(0,0,1)):cross(radial,vec3(1,0,0)));
  // The basis uses the root normal and cell seed, independent of the camera.
  vec3 x=side*cos(yaw)+cross(side,radial)*sin(yaw);
  uint root=uint(plantOffset+job.y*gridSize.x+job.x);
  float variant=pick(seed,12u);
  vec3 flow=canopyFlow(radial);
  if(kind==26) x=normalize(flow+.18*x);
  vec4 waves=vec4(gust*dot(flow,x),gust*dot(flow,cross(x,radial)),
                  windClock.x+6.28*variant,windClock.y+17.4*variant);
  if(aquatic) {
    vec3 current=side*.053+(kind==18
        ? oceanCurrent(marineWind-radial*dot(radial,marineWind),p.gradient.w,.3)
        : flow*(.024*exp(-p.gradient.w/50.)));
    waves=vec4(dot(current,x),dot(current,cross(x,radial)),marinePhase+6.28*variant,p.gradient.w);
    if(marineGrid!=0){
      vec3 pos=marineEye+rel;
      vec2 metres=vec2(dot(pos,marineEast),dot(pos,marineNorth));
      vec2 uv=.5+metres/marineExtent;
      if(all(lessThan(abs(uv-.5),vec2(.49)))){
        vec4 incident=textureLod(shelfStage,uv,0.),m=textureLod(shelfMotion,uv,0.);
        vec2 gridUV=(metres/marineAxis.z+marineAxis.xy)/marineAxis.w;
        float level=textureLod(gridStage,gridUV,0.).r;
        float stage=incident.x+(1.-smoothstep(6.,9.,m.w))*(level-incident.y);
        vec3 orbital=marineEast*m.x+marineNorth*m.y;
        waves.xy+=.23*vec2(dot(orbital,x),dot(orbital,cross(x,radial)));
        waves.w+=stage;
      }
    }
    brush.w=p.gradient.w; // water column above the holdfast
  }
  if(disturbed) {
    // On opposite sides of a track radial pushes cancel, while the
    // along-track component adds. Reeds follow that slipstream.
    if((kind==4 || kind==9) && dot(brush.xy,brush.xy)>.0001) {
      vec2 offset=.48/64.*normalize(brush.xy);
      vec2 flow=textureLod(wakeMap,uv+offset,0.).xy+textureLod(wakeMap,uv-offset,0.).xy;
      brush.xy=length(brush.xy)*normalize(brush.xy+.75*flow+vec2(.00001));
    }
    vec3 shove=wakeEast*brush.x+wakeNorth*brush.y;
    brush.xy=vec2(dot(shove,x),dot(shove,cross(x,radial)));
    if(visible && (kind==5 || kind==15) && brush.z>.10 && brush.w<.95) {
      uint id=atomicAdd(reservations,1u);
      if(id<256u) {
        puffs[id]=Puff(vec4(rel,size),vec4(radial,brush.w),vec4(x,brush.z));
        atomicAdd(puffCount,1u);
      }
    }
  }
  if(!aquatic && !haveSeason) sp=sampleSeasonGrid(radial);
  if(kind==4 || kind==7 || kind==8 || kind==9) size*=mix(.45,1.,sp.flora.x);
  uvec4 seasonPacked=uvec4(packHalf2x16(sp.climate.xy),packHalf2x16(sp.climate.zw),
                           packHalf2x16(sp.flora.xy),packHalf2x16(sp.flora.zw));
  vec2 distXY=aquatic?vec2(0):sampleFieldGrid(radial,3).climate.xy;
  float brackEst=radial.y>.99 ? 1.-smoothstep(4800.,8800.,length(radial.xz*(600000./max(radial.y,.001))-vec2(3600.,-1300.))) : 0.;
  vec4 extra=vec4(distXY,brackEst,aquatic?1.:mix(.40,1.,sp.flora.z));
  living[root]=Instance(vec4(rel,size),vec4(x,variant),vec4(radial,opacity),waves,
      vec4(dot(p.gradient.xyz,x),dot(p.gradient.xyz,cross(x,radial)),lean,aquatic?canyonShelf(radial):extra.w),
      brush,seasonPacked,extra);
  // Projected size controls when individual blades become subpixel. Upper
  // distances bound both the triangle budget and indirect reference bins.
  vec3 limits=treeLimits(size);
  int lod=treeLod(distance,limits);
  if(visible && aquatic) {
    // Judge canopy detail at the nearest point on the upright specimen.
    // Each colony draws exactly once, keeping its translucent edges solid.
    float nearest=length(rel+radial*clamp(-dot(rel,radial),0.,size));
    float fineRange=kind==18?19.:22.;
    if(kind>=22) fineRange=clamp(12.*size,5.,16.);
    int detail=nearest<fineRange?0:1;
    appendPlant(0,meshFor(kind,detail),root,1.);
  } else if(visible && tree) {
    if(countStats) atomicAdd(visibleTrees,1u);
    if(hizValid && hizOccluded(sphere,tight)) {
      deferCandidate((root<<5)|uint(kind));
    } else appendTree(0,kind,root,size,distance,dot(center,ahead),lod,limits);
  } else if(visible) {
    // Undisturbed flora may wait for the current-frame pyramid. Trampled
    // stems move beyond their resting sphere and always draw.
    bool subpixelGround=focalPixels>0. && z>18. && crownPixels(2.*tight,focalPixels,z)<.85;
    if(!subpixelGround) {
      if(countStats) atomicAdd(visibleGround,1u);
      if(kind<17 && hizValid && !disturbed && hizOccluded(sphere,tight)) {
        deferCandidate((root<<5)|uint(kind));
        if(countStats) atomicAdd(culledGround,1u);
      } else appendGround(0,kind,root,distance);
    }
  }
  for(int i=0;i<3;++i) if((mask & (2<<i))!=0) {
    int detail=max(lod,shadowTexel[i]>.20 || distance>220.?3:shadowTexel[i]>.06?2:1);
    // The sun-facing card comes from the same species mesh. Retain mesh
    // branches around nearby crowns and crossfade their silhouette into it.
    if(tree && detail==2) {
      float end=max(44.,2.4*size), start=end*.70;
      float card=smoothstep(start,end,distance);
      if(card>0.) {
        if(card<1.) appendPlant(i+1,meshFor(kind,2),root,1.-card);
        appendPlant(i+1,meshFor(kind,3),root,-card);
        continue;
      }
    }
    int casterLod=tree?detail:int(kind>=8 || distance>32. || i>0);
    if(!tree && casterLod>0 && disturbed) {
      // At player distance the shadow must include the same leaflets as
      // the detailed colour mesh. Ease back to the usual proxy at rest.
      float full=kind>=8?12.:27.;
      float match=smoothstep(.012,.16,length(brush.xy)*exp(-.54*brush.w))*
                  (1.-smoothstep(full-2.,full,distance));
      if(match>0.) {
        appendPlant(i+1,meshFor(kind,0),root,match);
        if(match<1.) appendPlant(i+1,meshFor(kind,1),root,match-1.);
        continue;
      }
    }
    appendPlant(i+1,meshFor(kind,casterLod),root,1.);
  }
}
)GLSL";

// At a distance smaller trees occupy a fraction of a pixel. Tint the lit
// ground by its unresolved canopy coverage, using the planet material's
// actual depth, slope, climate and waterline. Orbit needs no scatter grid.
inline const std::string macroVertex = R"GLSL(#version 460 core
void main() {
  vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
  gl_Position=vec4(2.*p-1.,0.,1.);
}
)GLSL";
inline const std::string standsGLSL = R"GLSL(
struct Plant { vec4 highSize,lowType,gradient; };
layout(std430,binding=0) readonly buffer Roots { Plant roots[]; };
uniform ivec4 standWindow;
uniform int standFace,standMask,standCells;
uniform vec3 eyeResidual;
)GLSL";

inline const std::string mistVertex = std::string(R"GLSL(#version 460 core
uniform vec3 eyeCenter;
uniform vec2 eyeCell;
flat out float shelter;
)GLSL") + standsGLSL + R"GLSL(
void main() {
  // Three vertices sample the stand once per screen triangle. No fragments
  // run above the canopy, in a clearing or at a protected waterway.
  vec3 up=normalize(eyeCenter);
  shelter=0.;
  for(int y=-1;y<=1;++y) for(int x=-1;x<=1;++x) {
    ivec2 id=ivec2(floor(eyeCell))+ivec2(x,y);
    if(any(lessThan(id,standWindow.xy)) || any(greaterThanEqual(id,standWindow.zw))) continue;
    ivec2 wrap=id&standMask;
    Plant tree=roots[wrap.y*(standMask+1)+wrap.x];
    if(tree.highSize.w<=0.) continue;
    vec3 delta=(eyeCenter-tree.highSize.xyz)+(eyeResidual-tree.lowType.xyz);
    float height=dot(delta,up), size=tree.highSize.w;
    float footprint=length(delta-up*height)/size;
    vec2 edge=abs(vec2(id)+.5-eyeCell);
    float influence=1.-smoothstep(1.,1.5,max(edge.x,edge.y));
    shelter=max(shelter,influence*(1.-smoothstep(.35,1.28,footprint))*
          (1.-smoothstep(.40,1.05,height/size))*smoothstep(-1.,.7,height));
  }
  vec2 uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
  gl_Position=shelter>.005?vec4(2.*uv-1.,0,1):vec4(2,2,0,1);
}
)GLSL";

inline const std::string mistFragment = "#version 460 core\n" + canopy::sampleGLSL + R"GLSL(
layout(binding=4) uniform sampler2D depthMap;
layout(binding=9) uniform sampler2DArrayShadow shadowMap;
uniform mat4 nearestLight;
uniform vec3 nearestOffset;
uniform vec3 ahead,rightRay,upRay,sun;
uniform vec2 jitter;
uniform float nearZ,farZ;
uniform bool reversed;
flat in float shelter;
out vec4 scatter;
void main() {
  ivec2 px=ivec2(gl_FragCoord.xy);
  float d=texelFetch(depthMap,px,0).r;
  float z=reversed?nearZ/max(d,1.e-9):nearZ*farZ/(farZ-d*(farZ-nearZ));
  vec2 xy=gl_FragCoord.xy*(2./vec2(textureSize(depthMap,0)))-1.-jitter;
  vec3 ray=ahead+xy.x*rightRay+xy.y*upRay;
  float reach=min(62.,z*length(ray));
  vec3 stepRay=normalize(ray)*(reach/8.);
  vec3 stepLight=(nearestLight*vec4(stepRay,0.)).xyz;
  float noise=fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));
  vec3 q=(nearestLight*vec4(nearestOffset,1.)).xyz+stepLight*noise;
  float lit=0.;
  for(int i=0;i<8;++i,q+=stepLight)
    lit+=texture(shadowMap,vec4(.5*q.xy+.5,0,q.z));
  float phase=.42+.58*pow(max(dot(normalize(ray),sun),0.),3.);
  float opacity=shelter*(1.-exp(-reach*.005));
  ForestLight stand=forestSample(stepRay*4.,normalize(forestUp.xyz));
  scatter=vec4(opacity*(vec3(.031,.047,.044)*stand.skyT+stand.bounce+
               vec3(.38,.35,.24)*(lit/8.)*phase),opacity);
}
)GLSL";
inline const std::string macroFragment = std::string(R"GLSL(#version 460 core
layout(binding=3) uniform sampler2D elevation;
layout(binding=4) uniform sampler2D depthMap;
layout(binding=5) uniform sampler2DArray climateMap;
layout(binding=6) uniform sampler2D waterways;
uniform vec3 highlandAxis;
uniform vec3 eyeCenter,rightRay,upRay,ahead,jungleAxis,jungleEast,jungleNorth;
layout(binding=7) uniform sampler2D duff;
layout(binding=8) uniform sampler2D groundMoss;
)GLSL") + standsGLSL + R"GLSL(
layout(std430,binding=6) readonly buffer CarpetRoots { Plant matRoots[]; };
uniform ivec4 matWindow;
uniform int matMask,matCells;
uniform vec2 soilOrigin,soilBlock;
uniform vec3 sun;
uniform bool hasLitter,hasGroundMoss;
uniform vec2 jitter,gateExtent;
uniform float nearZ,farZ;
uniform bool reversed;
out vec4 multiplier;
)GLSL" + voxelVolumesGLSL + faceFrameGLSL +
                                         shadowGLSL + shellTransitionGLSL +
                                         waterwayGLSL + frozenSurveyGLSL + seasonGridGLSL + snowGLSL +
                                         material_texture::stochasticGLSL +
                                         R"GLSL(
void main() {
  ivec2 px=ivec2(gl_FragCoord.xy);
  float d=texelFetch(depthMap,px,0).r;
  vec2 xy=gl_FragCoord.xy*(2./vec2(textureSize(depthMap,0)))-1.-jitter;
  float z=reversed?nearZ/max(d,1.e-9):nearZ*farZ/(farZ-d*(farZ-nearZ));
  vec3 rel=(ahead+xy.x*rightRay+xy.y*upRay)*z;
  vec3 n=cross(dFdx(rel),dFdy(rel));
  if(reversed?d<=0.:d>=1.) discard;
  float dist2=dot(rel,rel);
  vec3 world=eyeCenter+rel;
  float worldLen=length(world);
  float h=worldLen-WORLD_RADIUS_M;
  if(h<3. || h>=1450.) discard;
  vec3 up=world/worldLen;
  float flatness=abs(dot(n,up))*inversesqrt(max(dot(n,n),1.e-24));
  bool closeStand=standFace>=0 && dist2<67600. && flatness>.82;
  float distRel=sqrt(dist2);
  float fade=smoothstep(650.,4700.,distRel);
  if(fade<=0. && !closeStand) discard;
  if(distRel>7000. && shellDice(gl_FragCoord.xy)<shellShare(distRel)) discard;
  if(voxelCount>0 && voxelSkin(rel))discard;
  vec3 a=abs(up);
  int f=a.x>=max(a.y,a.z)?(up.x>0.?0:1):a.y>=a.z?(up.y>0.?2:3):(up.z>0.?4:5);
  vec2 st=vec2(dot(up,faceAxisU(f)),dot(up,faceAxisV(f)))/dot(up,faceOrigin(f));
  vec4 climate=textureLod(climateMap,vec3((.5*st+.5)*(384./385.)+.5/385.,float(f)),0.);
  vec2 p=st*WORLD_RADIUS_M;
  bool survey=f==2 && max(abs(p.x),abs(p.y))<24000.;
  if(snowSupply(h,seasonalSnowLine(sampleSeasonGrid(up).climate))>.35 ||
     (dot(up,highlandAxis)>.92 && climate.a>.22)) discard;
  if(survey && (protectedWaterway(p) || frozenSurvey(p) ||
                (p.x>-4200. && p.x<-1200. && p.y>-12800. && p.y<-9500.))) discard;
  if(dot(up,jungleAxis)>.9995) {
    vec2 offset=WORLD_RADIUS_M*vec2(dot(up,jungleEast),dot(up,jungleNorth))-vec2(2550.,5760.);
    if(all(lessThan(abs(vec2(dot(offset,vec2(.96,.28)),dot(offset,vec2(-.28,.96)))),gateExtent))) discard;
  }
  if(closeStand && f==standFace && h>.5) {
    vec2 chartCell=(atan(st)*.63661977+.5)*float(standCells);
    ivec2 cell=ivec2(floor(chartCell));
    float stand=0.,contact=0.,soil=0.;
    for(int y=-1;y<=1;++y) for(int x=-1;x<=1;++x) {
      ivec2 id=cell+ivec2(x,y);
      if(any(lessThan(id,standWindow.xy)) || any(greaterThanEqual(id,standWindow.zw))) continue;
      ivec2 wrapped=id & standMask;
      Plant tree=roots[wrapped.y*(standMask+1)+wrapped.x];
      float size=tree.highSize.w;
      if(size<=0.) continue;
      vec3 delta=(eyeCenter-tree.highSize.xyz)+(rel+eyeResidual-tree.lowType.xyz);
      float above=dot(delta,up);
      vec3 radial=delta-up*above;
      float foot=length(radial)/size;
      // Reject a prop, cave roof or ledge above the extrapolated root plane.
      float onGround=1.-smoothstep(1.2,3.5,abs(above-dot(radial,tree.gradient.xyz)));
      vec2 edge=abs(vec2(id)+.5-chartCell);
      onGround*=1.-smoothstep(1.,1.5,max(edge.x,edge.y));
      soil=max(soil,onGround*(1.-smoothstep(.80,1.85,foot)));
      stand=max(stand,(1.-smoothstep(.28,.98,foot))*onGround);
      contact=max(contact,(1.-smoothstep(.06,.32,foot))*onGround);
    }
    // A gap may have no mature tree in the stand grid. Use nearby living
    // carpet roots to identify its soil, excluding ledges and water surfaces.
    if(!survey && soil<1. && length(rel)<55.) {
      vec2 chart=(atan(st)*.63661977+.5)*float(matCells);
      ivec2 first=ivec2(floor(chart-.5));
      for(int k=0;k<4;++k) {
        ivec2 id=first+ivec2(k&1,k>>1);
        if(any(lessThan(id,matWindow.xy)) || any(greaterThanEqual(id,matWindow.zw))) continue;
        ivec2 wrap=id&matMask;
        Plant mat=matRoots[wrap.y*(matMask+1)+wrap.x];
        if(mat.highSize.w<=0.) continue;
        vec3 delta=(eyeCenter-mat.highSize.xyz)+(rel+eyeResidual-mat.lowType.xyz);
        float height=dot(delta,up);
        float error=abs(height-dot(delta-up*height,mat.gradient.xyz));
        float support=(1.-smoothstep(.18,.48,error))*(1.-smoothstep(.78,1.75,length(delta)));
        soil=max(soil,support*(1.-smoothstep(44.,55.,length(rel))));
      }
    }
    // Wet canopy gaps still collect litter and creeping moss. Keep the
    // survey clearings and intertidal flats on their original material.
    float carpet=survey?0.:smoothstep(.34,.59,climate.g)*
        smoothstep(4.,11.,h)*(1.-smoothstep(450.,1150.,h))*
        smoothstep(.91,.98,flatness)*soil*(1.-smoothstep(150.,260.,length(rel)));
    if(stand>0. || carpet>0.) {
      vec2 uv=soilOrigin+vec2(dot(rel,faceAxisU(f)),dot(rel,faceAxisV(f)))/1.26;
      vec2 uvX=dFdx(uv), uvY=dFdy(uv);
      float wetForest=smoothstep(.998,.9997,dot(up,jungleAxis))*smoothstep(.30,.55,climate.g);
      vec3 duffColor=vec3(.52,.46,.35);
      if(hasLitter) {
        vec3 plain=wetForest<.999?textureGrad(duff,uv,uvX,uvY).rgb:vec3(0);
        vec3 stamped=wetForest>.001?stampGrad(duff,materialStamps(uv,soilBlock),uvX,uvY,false).rgb:plain;
        duffColor=mix(plain,stamped,wetForest);
      }
      vec3 mossColor=vec3(.33,.44,.24);
      if(hasGroundMoss) {
        vec3 plain=wetForest<.999?textureGrad(groundMoss,uv*.5,uvX*.5,uvY*.5).rgb:vec3(0);
        vec3 stamped=wetForest>.001?stampGrad(groundMoss,materialStamps(.5*uv,.5*soilBlock),.5*uvX,.5*uvY,false).rgb:plain;
        mossColor=mix(plain,stamped,wetForest);
      }
      float moss=clamp(contact*.62+carpet*(.45+.55*smoothstep(.21,.57,mossColor.g))+
                       .18*stand,0.,1.);
      vec3 floorColor=mix(.33+1.65*duffColor*duffColor,
                          vec3(.30,.53,.41)+vec3(.93,1.81,1.14)*mossColor*mossColor,moss);
      floorColor*=mix(vec3(1),vec3(.79,.70,.67),wetForest);
      // Canopy occludes sky in shadow; retain the warm shafts through gaps.
      float coverage,lit=csmShadow(rel,up,sun,coverage);
      floorColor*=mix(vec3(1),vec3(.65,.80,.81),stand*(1.-lit));
      multiplier=vec4(mix(vec3(1),floorColor*(1.-.38*contact),
                         max(stand*(1.-smoothstep(70.,120.,length(rel))),.96*carpet)*
                         (survey?1.:mix(.30,1.,smoothstep(38.,55.,length(rel))))),1);
      return;
    }
  }
  float jungle=survey?0.:smoothstep(.30,.56,climate.g)*(1.-smoothstep(450.,1150.,h));
  float stands=survey?.68:(1.-smoothstep(.20,.6,climate.b))*max(.11,max(climate.a,abs(up.y)*.36));
  float cover=mix(stands,1.,jungle)*fade*smoothstep(.925,.986,flatness)*
      smoothstep(3.,22.,h)*(1.-smoothstep(1150.,1450.,h));
  multiplier=vec4(mix(vec3(1),mix(vec3(.65,.80,.72),vec3(.42,.72,.51),jungle),cover),1);
}
)GLSL";

inline const std::string outlineGLSL = R"GLSL(
layout(binding=8) uniform sampler2D outline;
uniform bool hasOutline;
bool isLeaf(float t) { return t==1. || t==4. || t==6.; }
bool leafGap(float t,vec2 uv) {
  return (isLeaf(t) || t==12.) && hasOutline && texture(outline,uv).r<.32;
}
// Once a fragment is killed, implicit derivatives are undefined on some drivers.
bool leafGap(float t,vec2 uv,vec2 dx,vec2 dy) {
  return (isLeaf(t) || t==12.) && hasOutline && textureGrad(outline,uv,dx,dy).r<.32;
}
)GLSL";

inline const std::string materialGLSL = R"GLSL(
layout(binding=2) uniform sampler2DArray specimen;
uniform bool hasScan;
// Octahedral encoding leaves room in the existing crown atlas for both
// sky visibility and a filtered lamina mask (branches remain opaque).
vec2 foldOct(vec2 v) { return (1.-abs(v.yx))*mix(vec2(-1),vec2(1),greaterThanEqual(v,vec2(0))); }
// Fresh and senescent blades retain the different pigments of the five scans.
vec3 pigment(float t, vec2 uv, vec2 uvDx, vec2 uvDy, float age, float variant) {
  if(isLeaf(t) || t==21.) {
    vec3 base=hasScan?pow(textureGrad(specimen,vec3(uv,0),uvDx,uvDy).rgb,vec3(1.9)):
                      vec3(.095,.22,.07);
    base=mix(vec3(dot(base,vec3(.26,.60,.14))),base,.76);
    return base*mix(vec3(.78,.93,.82),vec3(1.24,1.03,.75),variant)*
           mix(.86,1.15,clamp(age,0.,1.));
  }
  if(t==24.) return mix(vec3(.029,.051,.039),vec3(.081,.118,.077),.5*age+.5*variant);
  if(t==25.) return mix(vec3(.23,.041,.034),vec3(.38,.19,.058),clamp(.65*variant+.29*age,0.,1.));
  if(t==26.) return mix(vec3(.11,.092,.044),vec3(.41,.31,.13),age);
  if(t==27.) return mix(vec3(.063,.071,.077),vec3(.145,.143,.133),variant);
  if(t==11.) return mix(vec3(.040,.105,.021),vec3(.13,.26,.041),age);
  if(t==12.) {
    vec3 dry=hasScan?textureGrad(specimen,vec3(uv,0),uvDx,uvDy).rgb:vec3(.4);
    return (.24+dot(dry,vec3(.24,.64,.12)))*mix(vec3(.23,.067,.019),vec3(.58,.29,.066),variant)*(.78+.37*age);
  }
  if(t==15.) return mix(vec3(.081,.076,.069),vec3(.25,.23,.20),variant);
  if(t==13.) return vec3(.24,.15,.075);
  if(t==5.) return vec3(.28,.19,.066);
  if(t==7.) return vec3(.32,.20,.098);
  if(t==8.) return vec3(.097,.053,.027);
  if(t==9.) return vec3(.085,.137,.041);
  if(t==10. || t==22. || t==23.) return vec3(.24,.13,.048);
  return vec3(.120,.085,.055);
}
)GLSL";

inline const std::string crownGLSL =
    "const int cells=" + std::to_string(impostor::cells) +
    ",corners=" + std::to_string(impostor::corners) +
    ",slices=" + std::to_string(impostor::slices) +
    ";\nconst float minimumWeight=" + std::to_string(impostor::minimumWeight) +
    ";\n" + R"GLSL(
const int side=cells+1, views=side*side;
struct CrownView { vec4 right,up,front,extent; };
struct Atlas {
  CrownView view[views];
  vec4 hull[2*cells*cells*slices*corners];
  vec4 outline[views*corners];
};
layout(std430,binding=4) readonly buffer Projections { Atlas crown[]; };

// Same right-isosceles subdivision and cubic edge blend as impostor::lookup.
void projection(vec3 d,out int tri,out ivec3 ids,out vec3 weights) {
  vec2 oct=vec2(d.x+d.z,d.x-d.z)/(abs(d.x)+abs(d.z)+d.y);
  vec2 grid=clamp((oct+1.)*(.5*cells),vec2(0),vec2(cells));
  ivec2 cell=min(ivec2(grid),ivec2(cells-1));
  vec2 f=grid-vec2(cell);
  bool flip=(cell.x<cells/2)!=(cell.y<cells/2);
  if(flip) f.y=1.-f.y;
  int stepY=flip?-side:side;
  int a=cell.y*side+cell.x+(flip?side:0);
  ids=ivec3(a,a+(f.x<f.y?stepY:1),a+stepY+1);
  tri=2*(cell.y*cells+cell.x)+int(f.x<f.y);
  vec3 b=vec3(1.-max(f.x,f.y),abs(f.x-f.y),min(f.x,f.y));
  float ac=b.x*b.z, diagonal=ac/max(ac+b.y*(b.x+b.z),1.e-20);
  weights=b*b*(3.-2.*b)+6.*ac*b.y*vec3(.5*diagonal,1.-diagonal,.5*diagonal);
  weights*=smoothstep(vec3(minimumWeight),vec3(2.*minimumWeight),weights);
  weights/=weights.x+weights.y+weights.z;
}
float slabCentre(CrownView v,int slice) {
  return v.front.w+float(2*slice+1-slices)*v.extent.z;
}
)GLSL";
inline const std::string vertexInputs = R"GLSL(
layout(location=0) in vec3 point;
layout(location=1) in vec3 normal;
layout(location=2) in vec4 blade; // side, base-to-tip, tissue, flexibility
layout(location=3) in vec3 scan;  // registered scan UV and crown occlusion
)GLSL";

inline const std::string bakeVertex =
    "#version 460 core\n" + vertexInputs + crownGLSL + R"GLSL(
uniform int layer;
out vec3 N;
out vec2 uv;
out float ao,high,flush,sliceDepth;
flat out float tissue;
void main() {
  CrownView v=crown[layer/(views*slices)].view[(layer/slices)%views];
  vec2 projected=vec2(dot(point,v.right.xyz)-v.right.w,
                      dot(point,v.up.xyz)-v.up.w)/v.extent.xy;
  float depth=dot(point,v.front.xyz);
  float thickness=max(2.*v.extent.z,1.e-8);
  gl_Position=vec4(2.*projected-1.,-.99*(depth-v.front.w)/(slices*thickness),1.);
  // Depth through this slab, 0 at its far face and 1 at its near face.
  sliceDepth=(depth-slabCentre(v,layer%slices))/thickness+.5;
  N=normal; uv=scan.xy; tissue=blade.z; ao=scan.z; high=point.y; flush=blade.x;
}
)GLSL";
inline const std::string bakeFragment =
    "#version 460 core\nconst int slices=" + std::to_string(impostor::slices) +
    ";\n" + outlineGLSL + materialGLSL + R"GLSL(
uniform int layer;
uniform bool wholeCrown;
in vec3 N; in vec2 uv; in float ao,high,flush,sliceDepth; flat in float tissue;
layout(location=0) out vec4 color;
layout(location=1) out vec4 litNormal;
layout(location=2) out vec2 depthCoverage;
void main() {
  // The outer slabs extend to the specimen's own depth bounds.
  int slice=layer%slices;
  bool outside=(slice>0 && sliceDepth<0.) || (slice<slices-1 && sliceDepth>1.);
  vec2 uvDx=dFdx(uv),uvDy=dFdy(uv);
  if(tissue==16. || (outside && !wholeCrown) || leafGap(tissue,uv,uvDx,uvDy)) discard;
  color=vec4(pigment(tissue,uv,uvDx,uvDy,high,.52+.24*flush),1.);
  depthCoverage=vec2(clamp(sliceDepth,0.,1.),1.);
  vec3 n=dot(N,N)>1.e-12?normalize(N):vec3(0,1,0);
  vec2 oct=n.xy/(abs(n.x)+abs(n.y)+abs(n.z));
  if(n.z<0.) oct=foldOct(oct);
  litNormal=vec4(.5+.5*oct,isLeaf(tissue)?smoothstep(.012,.12,abs(flush)):0.,ao);
}
)GLSL";

inline std::string foliageVertex(bool caster, bool cards,
                                 bool farCrown = false,
                                 bool coverageOnly = false,
                                 bool opaqueCaster = false) {
  return std::string("#version 460 core\n") +
         (caster ? "#define CASTER\n" : "") +
         (coverageOnly ? "#define COVERAGE_ONLY\n" : "") +
         (opaqueCaster ? "#define OPAQUE_CASTER\n" : "") +
         (farCrown ? "#define FAR_CROWN\n" : "") +
         (cards ? "#define CARD_PASS\nconst bool cardPass=true;\n"
                : "const bool cardPass=false;\n") +
         vertexInputs + indirectGLSL + crownGLSL + responseGLSL +
         wakeChartGLSL + field::canopyTopGLSL +
         R"GLSL(
layout(binding=16) uniform sampler2D crownWake;
uniform bool hasWake;
uniform float brushPhase;
uniform mat4 vp;
uniform int firstSlot;
uniform vec3 lightDir,monsoonAxis;
// Both camera passes compile this same wind-displaced position.
invariant gl_Position;
#ifndef CASTER
out vec3 rel,N,leaf,objectMetres;
flat out vec3 localUp;
out vec2 scanUV;
out float occlusion,groundHeight,marineDepth,barkAbove;
flat out float vertexTissue,variant,fade,opacity,plantHeight,seasonRetain;
#if !defined(CASTER) && !defined(COVERAGE_ONLY)
flat out vec4 vSeasonClimate,vSeasonFlora;
flat out vec3 vDistBrack;
#endif
flat out ivec3 imageLayer;
flat out vec3 viewWeight;
out vec2 crownUV[3];
flat out vec2 depthSlope[3];
flat out vec3 axisX,axisZ;
#ifdef FAR_CROWN
out vec3 brickPoint;
flat out vec3 brickRay;
flat out int brickSpecies;
#endif
flat out vec3 plantCentre;
flat out float monsoon;
#elif !defined(OPAQUE_CASTER)
out vec3 rel;
#ifdef CARD_PASS
out vec2 cardUV;
flat out int cardLayer;
flat out float cardShed;
#else
out vec3 objectMetres;
out vec2 scanUV;
flat out float vertexTissue,leafRetain;
#endif
flat out float variant,fade,opacity,monsoon;
flat out vec3 plantCentre,monsoonAxis1,monsoonAxis2;
#endif
// The old card interpolates height-squared wind between its two horizontal
// rows. Keep those endpoints (also at the zenith) in each source frame. The
// resulting displacement is affine on the live plane and independent of how
// its silhouette is triangulated. Returns bend, ground seating and lean.
vec3 rowMotion(CrownView v,float depth,float row,float variant,vec2 grade) {
  vec3 lower=v.front.xyz*depth+v.up.xyz*v.up.w;
  vec3 upper=lower+v.up.xyz*v.extent.y;
  vec2 h=vec2(lower.y,upper.y);
  vec2 seat=(1.-smoothstep(.025,.30,h))*mix(.85,1.17,variant)*
            vec2(dot(grade,lower.xz),dot(grade,upper.xz))-.016;
  vec2 bend=max(h,vec2(0));
  bend*=bend;
  vec2 lean=max(h+seat,vec2(0));
  return mix(vec3(bend.x,seat.x,lean.x),vec3(bend.y,seat.y,lean.y),row);
}
void main() {
  uvec2 ref=refs[gl_BaseInstance+gl_InstanceID];
  Instance inst=living[ref.x];
  vec3 vLocalUp=inst.variation.xyz, vAxisX=inst.orient.xyz, vAxisZ=cross(vAxisX,vLocalUp);
  mat3 basis=mat3(vAxisX,vLocalUp,vAxisZ);
  float size=inst.rootSize.w;
  float vVariant=inst.orient.w, vOpacity=inst.variation.w, vFade=uintBitsToFloat(ref.y);
  float tissue=blade.z;
  float vMonsoon=tissue>=30.?0.:smoothstep(.998,.9997,dot(vLocalUp,monsoonAxis));
#ifndef CASTER
  localUp=vLocalUp; axisX=vAxisX; axisZ=vAxisZ;
  seasonRetain=inst.extra.w;
#ifndef COVERAGE_ONLY
  vSeasonClimate=vec4(unpackHalf2x16(inst.seasonPacked.x),unpackHalf2x16(inst.seasonPacked.y));
  vSeasonFlora=vec4(unpackHalf2x16(inst.seasonPacked.z),unpackHalf2x16(inst.seasonPacked.w));
  vDistBrack=inst.extra.xyz;
#endif
  plantHeight=size;
  plantCentre=inst.rootSize.xyz+vLocalUp*.5*size;
  monsoon=vMonsoon;
  variant=vVariant; opacity=vOpacity; fade=vFade;
  vertexTissue=tissue;
  imageLayer=ivec3(0);
#elif !defined(OPAQUE_CASTER)
  variant=vVariant; opacity=vOpacity; fade=vFade; monsoon=vMonsoon;
  plantCentre=inst.rootSize.xyz+vLocalUp*.5*size;
  if(vMonsoon>0. && (abs(vFade)<1. || vOpacity<1.)) {
    float invSpan=1./(2.7*size);
    monsoonAxis1=normalize(vLocalUp+.55*vAxisX)*invSpan;
    monsoonAxis2=normalize(vAxisZ+.47*vLocalUp)*invSpan;
  } else {
    monsoonAxis1=vec3(0); monsoonAxis2=vec3(0);
  }
  float vRetain=tissue>=30.?1.:inst.terrain.w;
#ifdef CARD_PASS
  cardShed=fract(sin(vVariant)*1763.7)>vRetain?1.:0.;
#else
  vertexTissue=tissue;
  bool seasonalLeaf=tissue==1. || tissue==4. || tissue==6. ||
                    tissue==21. || tissue==11. || tissue==5.;
  leafRetain=seasonalLeaf?vRetain:2.;
#endif
#endif
  vec3 p=point;
  if(cardPass) {
    vec3 motion=vec3(0); // bend, ground seating and lean
#ifdef CASTER
    vec3 toward=transpose(basis)*lightDir;
#else
    vec3 toward=transpose(basis)*(-inst.rootSize.xyz)-vec3(0,.55*size,0);
#endif
    // Invert the instance width before choosing a direction in bake space.
    toward.xz/=mix(.85,1.17,vVariant);
    toward.y=max(0.,toward.y);
    vec3 ray=dot(toward,toward)>1.e-12?normalize(toward):vec3(0,1,0);
    int species=gl_DrawID, slice=int(-1.-tissue), tri;
    ivec3 ids;
    vec3 vw=vec3(0);
#ifndef FAR_CROWN
    projection(ray,tri,ids,vw);
#endif
#ifndef CASTER
    viewWeight=vw;
    crownUV=vec2[3](vec2(0),vec2(0),vec2(0));
    depthSlope=crownUV;
#endif
#if defined(CASTER) || defined(FAR_CROWN)
    // The sun turns slowly, so each shadow takes the dominant view only.
    // Shadow passes draw one card (see Biosphere::prepare). It lies on
    // that view's mid plane and samples every slab.
#ifdef FAR_CROWN
    vec2 oct=vec2(ray.x+ray.z,ray.x-ray.z)/(abs(ray.x)+abs(ray.z)+ray.y);
    ivec2 grid=ivec2(clamp((oct+1.)*(.5*cells)+.5,vec2(0),vec2(cells)));
    int id=grid.y*side+grid.x;
    imageLayer=ivec3(species*views+id);
#else
    int id=ids[vw.x>=max(vw.y,vw.z)?0:vw.y>=vw.z?1:2];
#if defined(CARD_PASS) && !defined(OPAQUE_CASTER)
    cardLayer=(species*views+id)*slices;
#endif
#endif
    CrownView v=crown[species].view[id];
    p=crown[species].outline[id*corners+int(scan.x)].xyz;
    vec2 uv0=(vec2(dot(p,v.right.xyz),dot(p,v.up.xyz))-vec2(v.right.w,v.up.w))/v.extent.xy;
#ifdef FAR_CROWN
    crownUV[0]=uv0;
    brickPoint=p;
    brickRay=ray;
    brickSpecies=species;
#elif defined(CARD_PASS) && !defined(OPAQUE_CASTER)
    cardUV=uv0;
#endif
    motion=rowMotion(v,v.front.w,uv0.y,vVariant,inst.terrain.xy);
#else
    imageLayer=(species*views+ids)*slices+slice;
    p=crown[species].hull[((tri*slices+slice)*corners)+int(scan.x)].xyz;
    // Reproject the same local ray into each baked slab. Seat the geometry
    // at its blended depth; cell changes cannot change the depth plane.
    float blendedDepth=0.;
    vec3 center=vec3(0,.55,0);
    for(int i=0;i<3;++i) {
      if(vw[i]<=0.) continue; // the fragments skip this view too
      CrownView v=crown[species].view[ids[i]];
      float depth=slabCentre(v,slice);
      float inv=1./dot(ray,v.front.xyz);
      vec3 hit=p+ray*((depth-dot(p,v.front.xyz))*inv);
      crownUV[i]=(vec2(dot(hit,v.right.xyz),dot(hit,v.up.xyz))-vec2(v.right.w,v.up.w))/v.extent.xy;
      motion+=vw[i]*rowMotion(v,depth,crownUV[i].y,vVariant,inst.terrain.xy);
      depthSlope[i]=vec2(dot(ray,v.right.xyz),dot(ray,v.up.xyz))*inv*(2.*v.extent.z)/v.extent.xy;
      blendedDepth+=vw[i]*(depth-dot(center,v.front.xyz))*inv;
    }
    p+=ray*(blendedDepth-dot(p-center,ray));
#endif
    p.xz*=mix(.85,1.17,vVariant);
    p.y+=motion.y;
    p.x+=inst.terrain.z*motion.z;
    p.xz+=inst.breeze.xy*(.112*motion.x);
    vec3 vRel=inst.rootSize.xyz+basis*(size*p);
    gl_Position=vp*vec4(vRel,1.);
#ifndef CASTER
    groundHeight=size*(p.y-dot(inst.terrain.xy,p.xz));
    rel=vRel;
    barkAbove=size*p.y; N=vLocalUp; leaf=vec3(0); scanUV=vec2(0); occlusion=1.; objectMetres=vec3(0); marineDepth=0.;
#elif !defined(OPAQUE_CASTER)
    rel=vRel;
#endif
    return;
  }
  // Sway and gust phases are evaluated once per plant in compute. Stiff
  // bases stay attached while the soft margins take the higher harmonics.
  bool root=tissue==16.;
  // Roots have a metre-scale reach even on the tallest emergents.
  if(root) p=p*(clamp(size,14.,26.)/size)+vec3(blade.x,0,blade.w);
#if !defined(CASTER) || (!defined(OPAQUE_CASTER) && !defined(CARD_PASS))
  objectMetres=p*size;
#endif
  float bend=max(0.,p.y)*max(0.,p.y);
  p.xz*=mix(.85,1.17,vVariant);
  // Colour passes split the detailed slots into several multi-draws.
  int drawSlot=gl_DrawID+firstSlot;
  int groundMesh=drawSlot>=12?(drawSlot-12)%groundKinds:-1;
  // Low cushions spread along the bank. All shoots on a cushion follow its
  // profile, including those near the rim, in both mesh and caster passes.
  float cushionHeight=groundMesh==9?mix(1.,.44+.33*vVariant,vMonsoon):1.;
  p.y*=cushionHeight;
  bool followsGrade=groundMesh>=0; // understory follows the sampled root plane
  bool wall=(inst.brush.w>25. || (inst.terrain.w>.0 && inst.brush.w>8.)) && inst.brush.w<120. && length(inst.terrain.xy)>.8 &&
            (groundMesh==17 || groundMesh==18); // fan and sponge
  if(wall) {
    vec3 wallN=normalize(vec3(-inst.terrain.x,1.,-inst.terrain.y));
    vec3 right=normalize(vec3(1.,inst.terrain.x,0.));
    basis=basis*mat3(right,wallN,cross(right,wallN));
    followsGrade=false;
  }
  float collar=followsGrade || root?1.:1.-smoothstep(.025,.30,p.y);
  if(tissue>=30.) collar=wall?0.:1.-smoothstep(.04,.24,p.y);
  // A wall colony roots into the face. The tile interpolates a steep face
  // between coarse posts, so seat the holdfast 10 cm into the stone.
  p.y+=collar*dot(inst.terrain.xy,p.xz)-(root?.011/size:wall?.016+.10/size:.016);
  p.x+=inst.terrain.z*max(p.y,0.);
  vec2 load=inst.breeze.xy;
  float flex=groundMesh<0?0.:.29;
  bool flexible=!root && (groundMesh<7 || groundMesh==12) && groundMesh!=3 && tissue!=14.;
  if(flexible) {
    float tip=blade.w*(.22+.78*abs(blade.x));
    float flutter=tip*sin(inst.breeze.w+dot(point,vec3(9.,4.,-7.)));
    if(groundMesh<0) {
      // Subtle trunk storm-wind flex (0 below 10% height so climbed buttresses stay
      // pinned to exact colliders, and mirrored identically by bark-attached props).
      float trunkBend=smoothstep(.10,1.,max(0.,p.y))*max(0.,p.y);
      p.xz+=load*(.014*trunkBend);
      float gustWave=tip*sin(inst.breeze.z+dot(point.xz,vec2(4.3,3.6)));
      p.xz+=load*(.018*gustWave+.014*flutter);
      p.y+=length(load)*(.006*gustWave+.008*flutter);
      if(tissue==22. || tissue==23.) {
        float podHang=smoothstep(.04,.86,scan.y);
        float swing=sin(inst.breeze.z*1.15+vVariant*6.283+dot(point.xz,vec2(8.,7.)));
        vec2 podFlow=load*(.034*podHang*(.55+.45*swing))+
            vec2(-load.y,load.x)*(.012*podHang*cos(inst.breeze.z*.88+vVariant*4.7));
        p.xz+=podFlow;
        p.y-=length(podFlow)*.16;
      }
    } else {
      float lever=min(length(point.xz),.85)*smoothstep(.03,.39,point.y);
      float branch=lever*sin(inst.breeze.z+dot(point.xz,vec2(4.3,3.6)));
      p.xz+=load*(flex*bend+.082*branch+.061*flutter);
      p.y+=length(load)*(.019*branch+.55*.061*flutter);
    }
  }
  if(tissue==32. || tissue==33.) {
    // Current-facing lobes and age vary the silhouette of each colony.
    float growing=smoothstep(.08,1.,p.y);
    p.xz+=growing*vec2(.14*sin(5.*p.y+6.28*vVariant),.12*cos(4.*p.y+7.9*vVariant));
    p.x*=.78+.49*vVariant;
  }
  if(inst.brush.w>120. && (tissue==35. || tissue==45. || tissue==36. || tissue==47.)) {
    float lever=max(0.,p.y);
    p.xz+=lever*lever*(inst.breeze.xy*.65+
        vec2(.022,.013)*sin(inst.breeze.z+3.2*p.y+2.*vVariant));
  }
#ifndef CASTER
  vec2 kelpSlope=vec2(0);
#endif
  if(tissue==30.) {
    float t=max(0.,p.y);
    p.xz+=inst.breeze.xy*pow(t,1.5)*(.82+.23*sin(inst.breeze.z-2.9*t));
  } else if(tissue==31. || tissue==46.) {
    float t=max(0.,p.y), phase=inst.breeze.z-3.4*t;
    vec2 flow=inst.breeze.xy/(1.+length(inst.breeze.xy));
    vec2 bend=flow*(.62+.88*sin(phase));
    p.xz+=bend*t*sqrt(t);
#ifndef CASTER
    kelpSlope=1.5*sqrt(t)*bend-2.992*t*sqrt(t)*flow*cos(phase);
#endif
  }
  if(tissue==30. || tissue==31. || tissue==46.)
    p.y=canopyTop(p.y*size,inst.brush.w,inst.breeze.w-inst.brush.w)/size;
#ifndef CASTER
  marineDepth=max(0.,inst.brush.w-size*(wall?dot(basis*p,vLocalUp):p.y));
#endif
  int profile=responseProfile(groundMesh,tissue);
  vec4 brush=inst.brush;
  vec3 samplePoint=point;
  if(groundMesh<0 && profile==3 && hasWake && dot(inst.rootSize.xyz,inst.rootSize.xyz)<6400.) {
    vec3 metres=p*size;
    float clearance=metres.y-dot(inst.terrain.xy,metres.xz);
    if(clearance>0. && clearance<2.8) {
      vec2 uv=(wakeEye+chartVector(inst.rootSize.xyz+basis*metres))/64.+.5;
      brush=chartWake(crownWake,uv);
      // Flexibility runs from 0 at the petiole to 1 at the tip, so a low
      // leaf bends about its twig instead of sliding off it.
      brush.xyz*=(1.-smoothstep(1.6,2.8,clearance))*clamp(blade.w,0.,1.);
      vec3 push=wakeEast*brush.x+wakeNorth*brush.y;
      brush.xy=vec2(dot(push,vAxisX),dot(push,vAxisZ));
      samplePoint=metres;
    }
  }
  float phase=brushPhase+17.4*vVariant;
  vec3 contactOffset=brushOffset(profile,samplePoint,brush,phase);
  p+=groundMesh<0?contactOffset/size:contactOffset;
  if(followsGrade) p.y+=dot(inst.terrain.xy,contactOffset.xz);
  precise vec3 vRel=inst.rootSize.xyz+basis*(size*p);
  precise vec4 clipPos=vp*vec4(vRel,1.);
  gl_Position=clipPos;
#ifndef CASTER
  groundHeight=size*(p.y-dot(inst.terrain.xy,p.xz));
  rel=vRel;
  barkAbove=dot(vRel-inst.rootSize.xyz,vLocalUp);
  leaf=blade.xyw; scanUV=scan.xy; occlusion=scan.z;
#ifdef COVERAGE_ONLY
  N=vLocalUp;
#else
  vec3 n=normal;
  n.y/=cushionHeight;
  if(profile!=0 && dot(brush.xyz,brush.xyz)>.000001) {
    vec3 slope=(brushOffset(profile,samplePoint+vec3(0,.004,0),brush,phase)-contactOffset)/.004;
    if(profile==4) {
      float fold=min(1.,length(brush.xy))*exp(-.38*brush.w)*smoothstep(.003,.14,samplePoint.y);
      n.xz/=1.-.68*fold;
    }
    n.y=(n.y-dot(n.xz,slope.xz))/max(.16,1.+slope.y);
  }
  n.xz/=mix(.85,1.17,vVariant);
  n.x-=collar*inst.terrain.x*n.y;
  n.z-=collar*inst.terrain.y*n.y;
  n.y-=inst.terrain.z*n.x+dot(kelpSlope,n.xz);
  if(flexible) n.y-=2.*flex*max(point.y,0.)*dot(load,n.xz);
  N=basis*n;
#endif
#elif !defined(OPAQUE_CASTER)
  rel=vRel;
#ifndef CARD_PASS
  scanUV=scan.xy;
#endif
#endif
}
)GLSL";
}

// Marine tissue shares the seabed's light: refracted sun through the cascade
// shadows, caustic focus from the waves, the sky probe, and the same
// spectral ladder down the water column. Below the photic zone only the
// diver lamp at the eye remains.
inline const std::string marineGLSL = R"GLSL(
uniform sampler2D grain;
uniform float marineClock;
float reefHash(vec3 p) {
  p=fract(p*vec3(.1031,.1030,.0973));
  p+=dot(p,p.yxz+33.33);
  return fract((p.x+p.y)*p.z);
}
float reefNoise(vec3 p) {
  vec3 i=floor(p), f=p-i;
  f=f*f*(3.-2.*f);
  const vec2 k=vec2(0,1);
  float a=mix(mix(reefHash(i),reefHash(i+k.yxx),f.x),mix(reefHash(i+k.xyx),reefHash(i+k.yyx),f.x),f.y);
  float b=mix(mix(reefHash(i+k.xxy),reefHash(i+k.yxy),f.x),mix(reefHash(i+k.xyy),reefHash(i+k.yyy),f.x),f.y);
  return mix(a,b,f.z);
}
// Each octave turns off the lattice axes of the one before.
const mat3 reefTurn=mat3(.00,.80,.60,-.80,.36,-.48,-.60,-.48,.64);
float reefFbm(vec3 p) {
  float a=.5*reefNoise(p);
  p=reefTurn*p*2.03; a+=.25*reefNoise(p);
  p=reefTurn*p*2.01; a+=.125*reefNoise(p);
  return a/.875;
}
// Perturb a normal by the screen-space gradient of a height in metres.
vec3 reefBump(vec3 n,float h) {
  vec3 dx=dFdx(rel),dy=dFdy(rel);
  vec3 r1=cross(dy,n),r2=cross(n,dx);
  float det=dot(dx,r1);
  vec3 bent=abs(det)*n-sign(det)*(dFdx(h)*r1+dFdy(h)*r2);
  return dot(bent,bent)>1.e-36?normalize(bent):n;
}
// Calcified ivory, ochre, terracotta, dusty rose and coralline burgundy.
vec3 reefPalette(float v) {
  const vec3 c0=vec3(.44,.35,.22),c1=vec3(.43,.25,.085),c2=vec3(.37,.13,.060),
             c3=vec3(.41,.19,.17),c4=vec3(.25,.060,.070);
  float x=fract(v*1.618+.11)*4.;
  return x<1.?mix(c0,c1,x):x<2.?mix(c1,c2,x-1.):x<3.?mix(c2,c3,x-2.):mix(c3,c4,x-3.);
}
vec3 marineRadiance(vec3 up,vec3 view,vec3 n,float tissue) {
  float footprint=max(length(dFdx(rel)),length(dFdy(rel)));
  float frac=clamp(objectMetres.y/max(plantHeight,.01),0.,1.);
  // Detail fades before a pixel spans its feature.
  float fine=1.-smoothstep(.0012,.005,footprint), mid=1.-smoothstep(.006,.05,footprint);
  bool blade=leaf.z>.00001;
  if(dot(n,view)<0.) n=-n;
  vec3 local=objectMetres+variant*vec3(17.,-9.,23.);
  vec3 albedo=vec3(.2), transTint=vec3(1), glow=vec3(0);
  float rough=.65, thin=0., wrap=0., ao=clamp(occlusion,.25,1.), sheen=0.;
  vec3 sheenTint=vec3(1.);
  if(tissue==30.) {
    // Seagrass: sunlit olive-emerald to golden-tan strap blades, pale sheath,
    // parallel veins, and warm golden tips that glow when backlit on shallow reefs.
    float tip=smoothstep(.48,1.,leaf.y);
    albedo=mix(vec3(.078,.130,.032),vec3(.168,.182,.044),variant);
    albedo=mix(vec3(.18,.16,.085),albedo,smoothstep(0.,.12,leaf.y));
    float vein=1.-abs(sin(leaf.x*7.85));
    albedo*=(.90+.14*vein)*(.82+.36*reefNoise(local*vec3(9.,40.,9.)));
    float crust=smoothstep(.62,.82,reefNoise(local*61.))*tip;
    albedo=mix(albedo,vec3(.24,.18,.070),tip*(.42+.38*variant));
    albedo=mix(albedo,vec3(.28,.26,.20),crust*.55*mid);
    n=reefBump(n,.0005*vein*mid);
    thin=.84*(1.-.6*crust); transTint=vec3(.92,1.15,.34); rough=.38;
  } else if(tissue==31.) {
    if(blade) {
      // Giant kelp blade: deep wet olive-emerald lamina, darker midrib, ruffled
      // margins and crisp longitudinal corrugations that glow translucent golden-olive when backlit.
      float rib=exp(-16.*abs(leaf.x)), margin=smoothstep(.45,1.,abs(leaf.x));
      albedo=mix(vec3(.026,.048,.008),vec3(.076,.092,.014),.52*variant+.48*leaf.y);
      albedo*=1.-.34*rib+.14*margin;
      float warp=reefFbm(local*2.4);
      float vein=leaf.x*(36.+6.*variant)+4.8*warp+3.1*sin(3.6*leaf.y+4.*variant);
      float ribs=sin(vein)*(.5+.5*cos(.41*vein+warp));
      float resolved=1.-smoothstep(.45,2.5,fwidth(vein));
      float blister=reefNoise(local*19.);
      float corrugation=clamp(.54+.44*warp+.22*blister+.40*ribs*resolved,.24,1.46);
      albedo*=corrugation;
      n=reefBump(n,.026*ribs*resolved+.008*blister*mid);
      thin=mix(.94,.24,rib)*clamp(.44+.70*warp+.32*ribs*resolved,.20,1.25);
      transTint=vec3(.96,.90,.16); rough=.13+.08*warp;
    } else {
      // Stipe: glossy, thick, dark wet kelp-olive with specular sheen.
      albedo=vec3(.036,.044,.010)*(.80+.40*reefNoise(local*30.));
      thin=.28; transTint=vec3(.88,.66,.10); rough=.14;
    }
  } else if(tissue==46.) {
    float polar=scanUV.y;
    float groove=cos(43.9823*scanUV.x+.8*polar);
    float freckle=smoothstep(.69,.88,reefNoise(local*57.));
    // Glossy deep olive-bronze pneumatocyst bulb with stained-glass burnt-honey glowing heart.
    albedo=mix(vec3(.062,.040,.005),vec3(.128,.076,.009),variant)*(.84+.16*groove);
    albedo=mix(albedo,vec3(.085,.088,.024),freckle*.16*mid);
    n=reefBump(n,.0024*groove*mid); thin=.86; rough=.09; transTint=vec3(1.,.52,.04);
  } else if(tissue==48. || tissue==49.) {
    float rim=smoothstep(.5,.91,leaf.y);
    albedo=mix(vec3(.16,.14,.10),vec3(.50,.45,.35),rim)*(.74+.45*reefNoise(local*32.));
    if(tissue==49.) { albedo=vec3(.032,.14,.13); glow=vec3(.014,.20,.17)*rim; }
  } else if(tissue==32.) {
    // Branching stony coral over a calcified skeleton: corallite pits,
    // mottled pigment and pale growing tips.
    albedo=reefPalette(variant)*(.76+.48*reefFbm(local*7.));
    float tip=smoothstep(.72,1.,leaf.y)*smoothstep(.30,.85,frac);
    albedo=mix(albedo,min(albedo*1.35+vec3(.05,.045,.035),vec3(.75)),.55*tip);
    float pits=smoothstep(.55,.85,reefNoise(local*150.));
    albedo*=1.-.24*pits*fine;
    n=reefBump(n,-.0010*pits*fine+.0016*(reefNoise(local*38.)-.5)*mid);
    float inner=1.-smoothstep(.05,.38,length(objectMetres.xz)/max(plantHeight,.01));
    ao*=1.-.42*inner*(1.-frac);
    thin=.06; transTint=vec3(1.,.70,.55); rough=.78; wrap=.25;
  } else if(tissue==33.) {
    // Gorgonian fan: rust to burgundy rods furred with polyps.
    albedo=mix(vec3(.29,.072,.058),vec3(.46,.20,.07),variant)*(.80+.40*reefFbm(local*12.));
    albedo*=.86+.28*reefNoise(local*210.)*fine;
    if(marineDepth>24. || canyonShelf(up)>.0) albedo*=vec3(.42,.45,.42);
    thin=.45; transTint=vec3(1.,.36,.20); rough=.82;
  } else if(tissue==34.) {
    // Barrel sponge: ochre to terracotta with pores between the ridges.
    albedo=mix(vec3(.32,.15,.075),vec3(.46,.29,.15),variant)*(.82+.36*reefFbm(local*5.));
    if(marineDepth>24. || canyonShelf(up)>.0) albedo=mix(vec3(.58,.28,.078),vec3(.36,.18,.34),
                       smoothstep(.44,.68,variant+.13*sin(local.x*2.1)))*(.68+.58*reefFbm(local*5.));
    float pores=smoothstep(.62,.86,reefNoise(local*48.));
    albedo*=1.-.35*pores*mid;
    n=reefBump(n,-.004*pores*mid);
    rough=.88; wrap=.20; thin=.05; transTint=vec3(1.,.6,.4);
  } else if(tissue==35.) {
    // Vestimentiferan vent-lawn tube: refined pale slate-teal / calcified jade stalks
    // contrasting organically against dark fractured obsidian basalt plates.
    float rings=sin(objectMetres.y*170.+6.*reefNoise(local*vec3(20.,4.,20.)))*(1.-smoothstep(.003,.010,footprint));
    albedo=mix(vec3(.048,.115,.135),vec3(.175,.32,.355),smoothstep(.06,.72,frac));
    albedo*=(.90+.10*rings)*(.78+.36*reefFbm(local*11.));
    n=reefBump(n,.0007*rings);
    rough=.44; thin=.14; transTint=vec3(.50,.85,.92);
  } else if(tissue==45.) {
    // Wet, blood-filled gill lamellae: deep crimson in the folds between
    // pleats, a thin bright margin where haemoglobin shows through.
    float pleat=sin(leaf.x*18.85+.8*reefNoise(local*35.))*mid;
    float fold=.5+.5*pleat;
    albedo=mix(vec3(.065,.003,.005),vec3(.28,.012,.016),leaf.y)*(.62+.38*fold);
    albedo=mix(albedo,vec3(.40,.026,.020),.36*smoothstep(.74,1.,leaf.y)*fold);
    n=reefBump(n,.0009*pleat);
    thin=.72; transTint=vec3(1.,.18,.08); rough=.28;
    sheen=.12; sheenTint=vec3(1.,.44,.38);
  } else if(tissue==36. || tissue==47.) {
    // Sea pen: a fleshy, translucent rachis and leaves whose polyps carry
    // beads of light that fade toward the leaf roots.
    bool cyan=variant>=.53;
    vec3 pigment=cyan?vec3(.020,.26,.28):vec3(.46,.14,.024);
    vec3 light=cyan?vec3(.10,.95,1.05):vec3(1.25,.52,.09);
    float flesh=reefNoise(local*24.);
    float annuli=sin(objectMetres.y*95.+3.*flesh)*mid;
    albedo=pigment*(.30+.20*flesh+.06*annuli)*(.62+.38*smoothstep(.0,.55,frac));
    n=reefBump(n,.0004*annuli);
    if(tissue==47.) {
      float tip=smoothstep(.20,.92,leaf.y);
      albedo=mix(albedo,vec3(.70,.64,.50),tip*.42);
      float bead=exp(-40.*(leaf.y-.88)*(leaf.y-.88));
      float pulse=.80+.20*sin(marineClock*1.7+variant*31.+objectMetres.y*40.);
      glow=light*(.03+1.6*bead*pulse)*smoothstep(.15,.85,frac);
    } else if(blade) {
      // The polyp row along each leaf ray glows as a string of beads that
      // brightens toward the leaf margin and fades at the rachis and tip.
      float row=leaf.y*6.-.7;
      float beads=pow(.5+.5*cos(6.2831853*row),6.);
      float ridge=smoothstep(.08,.45,leaf.y)*(1.-smoothstep(.80,1.,leaf.y));
      glow=light*(.03+1.1*beads)*ridge*smoothstep(.15,.85,frac);
    }
    rough=.52; thin=.70; wrap=.35; transTint=cyan?vec3(.35,1.,1.):vec3(1.,.55,.20);
    sheen=.06; sheenTint=light;
  } else if(tissue==37.) {
    if(blade) {
      // Euplectella wall: milky silica gauze. Square spicule mesh crossed by
      // the two diagonal families, with soft gaps that pass the lamps.
      float tt=scanUV.y, uu=scanUV.x;
      float swirl=(1.85*tt+.65*tt*tt)/6.2831853;
      vec4 coord=vec4(18.*(uu+swirl),18.*(uu-swirl),36.*uu,26.*tt);
      vec4 gap=min(fract(coord),1.-fract(coord)), aa=fwidth(coord)+1e-4;
      float irregular=reefNoise(local*55.);
      vec4 strand=1.-smoothstep(vec4(.035+.04*irregular),vec4(.035+.04*irregular)+aa+.07,gap);
      float weave=clamp(max(max(strand.x,strand.y),.45*max(strand.z,strand.w)),0.,1.)*mid;
      // Face-on the gauze is one thin layer and the dark water shows through;
      // toward the silhouette the layers stack into milky silica.
      float NoVw=abs(dot(n,view));
      float layers=mix(1.,.38,smoothstep(.15,.85,NoVw));
      // Square windows open in the middle of each mesh cell; elsewhere the
      // gauze is a milky film that the strands thicken only slightly.
      vec2 cell=min(gap.zw,vec2(.5));
      float window=smoothstep(.26,.42,min(cell.x,cell.y)*(1.-.5*irregular));
      vec3 film=vec3(.17,.185,.18)*(.88+.20*reefNoise(local*30.));
      albedo=mix(film,vec3(.31,.33,.31),weave);
      albedo=mix(albedo,vec3(.045,.055,.060),.65*window*(1.-weave));
      albedo=mix(albedo,vec3(.32,.34,.32),.60*(1.-smoothstep(.10,.55,NoVw)));
      albedo*=.55+.45*layers;
      n=reefBump(n,.0005*weave);
      rough=mix(.60,.40,weave); thin=mix(.95,.55,weave); wrap=.45;
      transTint=vec3(.82,.92,.98); sheen=.30; sheenTint=vec3(.70,.84,.90);
      ao=max(ao,.75);
    } else {
      // Silica spicules reflect along the struts of the open basket; the
      // anchoring stalk is older and greyer.
      albedo=mix(vec3(.15,.16,.15),vec3(.33,.35,.33),smoothstep(.16,.68,frac));
      albedo*=.87+.22*reefNoise(local*47.);
      rough=.40; thin=.55; sheen=.12; sheenTint=vec3(.72,.86,.92);
    }
  } else if(tissue==38.) {
    float knobs=reefFbm(local*22.);
    float pits=smoothstep(.60,.79,reefNoise(local*125.))*fine;
    albedo=mix(vec3(.007,.009,.013),vec3(.026,.030,.038),knobs)*(1.-.28*pits);
    n=reefBump(n,.006*knobs*mid-.0011*pits);
    rough=.18+.16*knobs+.10*pits;
  } else if(tissue==39.) {
    // Reef rock: grey calcarenite, coralline crust on the shoulders, turf
    // algae on the tops and sand settled in the hollows.
    float crust=reefFbm(local*3.2), grainy=reefFbm(local*26.);
    float top=smoothstep(.10,.70,dot(n,up));
    albedo=mix(vec3(.12,.11,.09),vec3(.22,.20,.16),grainy);
    albedo=mix(albedo,mix(vec3(.26,.085,.08),vec3(.38,.17,.14),grainy),.85*smoothstep(.36,.56,crust));
    albedo=mix(albedo,vec3(.095,.105,.042),.60*top*smoothstep(.50,.70,crust+.3*grainy));
    albedo=mix(albedo,vec3(.44,.40,.30),.50*top*smoothstep(.62,.80,grainy));
    if(marineDepth>22. || canyonShelf(up)>.0) albedo*=vec3(.30,.31,.33);
    n=reefBump(n,(.014*(grainy-.5)+.030*crust)*mid);
    rough=.90; wrap=.15; ao=max(ao,.7);
  }
  // Light reaching the tissue under water.
  // Below 400 m depth, surface sunlight attenuation exp(-400*0.032) < 2.7e-6 (exact zero in sRGB/FP16).
  float contact=1.-smoothstep(0.,.35,groundHeight);
  if(tissue!=36. && tissue!=39.) ao*=1.-.5*contact;
  float NoV=max(dot(n,view),.02);
  vec3 through=thin>0.?pow(max(albedo,vec3(0)),vec3(.55))*transTint:vec3(0);
  albedo=smothered(albedo,rel,max(0.,dot(n,up)));
  storeMaterial(albedo,n,rough);
  vec3 L=vec3(0);
  if(marineDepth<400.) {
    vec3 sunW=-refract(-sun,up,1./1.333);
    sunW=dot(sunW,sunW)<.25?up:normalize(sunW);
    vec3 sunL=sunColorAt(up,0.);
    float NoL=dot(n,sunW), coverage, lit=0.;
    if(dot(sunL,vec3(1.))>0.) lit=csmShadow(rel,NoL<0. && thin>0.?-n:n,sun,coverage);
    float lens=marineDepth<41.?reefLens(materialOrigin,eyeInMaterial+rel,up,sunW,marineDepth,marineClock,footprint):1.;
    vec3 direct=sunL*lit*lens;
    float diffuse=max((NoL+wrap)/(1.+wrap),0.);
    vec3 H=normalize(sunW+view);
    float alpha=max(rough*rough,.02);
    vec3 F=fresnelSchlick(vec3(.02),max(dot(view,H),0.));
    vec3 spec=distributionGGX(max(dot(n,H),0.),alpha)*visibilityGGX(NoV,max(NoL,0.),alpha)*F;
    vec3 sky=skyIrradiance(n,up,sun)*ao;
    // Thin tissue glows when the sun or the bright water above stands behind
    // it, most when the eye looks toward the light through it.
    float back=max(-NoL,0.), forward=pow(max(dot(view,-sunW),0.),4.);
    // A blade passes on light from the whole bright hemisphere above it.
    vec3 behind=thin>0.?mix(skyIrradiance(-n,up,sun),skyIrradiance(up,up,sun),.5)*(.5+.5*ao):vec3(0);
    // Kelp pigment filters the cyan skylight behind a blade to rich olive-bronze;
    // shadowed blades keep deep kelp-umber while sun-aligned blades ignite amber-gold.
    if(tissue==31. || tissue==46.) behind*=vec3(.52,.28,.10);
    vec3 transmitted=through*thin*(direct*back*(.5+1.8*forward)+behind*(.5+1.1*forward));
    if(tissue==31. && blade) {
      transmitted+=through*thin*sunL*lens*mix(.15,1.,lit)*(.10+.38*back+1.65*forward)*vec3(.92,.40,.06);
    }
    vec3 bed=albedo*(direct*diffuse*(1.-F)+sky)+direct*(PI*spec*max(NoL,0.))+transmitted;
    L=underwaterLight(bed,marineDepth,columnAt(up));
    if(tissue==31. || tissue==46.) {
      // Deep glossy olive-emerald corrugation contrast paired with translucent
      // backlit golden-olive fronds and stained-glass burnt-honey pneumatocysts.
      L*=vec3(.94,.86,.42);
      float energy=dot(sunL,vec3(.24,.64,.12))*reefThrough(marineDepth,marineDepth,columnAt(up)).w;
      float forwardLobe=pow(max(0.,dot(-view,sunW)),2.85);
      float pathComp=1.+.055*min(length(rel),13.);
      float sheenSpec=pow(max(dot(n,H),0.),34.)*max(NoL,0.)*lit;
      // Convex amber pneumatocyst: glossy dark olive-bronze rim with a fiery translucent
      // burnt-honey glowing heart around the blazing surface sun disc (zero pale-peach blowout).
      float podHeart=pow(NoV,2.85)*(.18+.82*forwardLobe);
      float podBack=clamp((.22-NoL)/1.22,0.,1.);
      float membrane=tissue==46.?(.05+.95*podHeart):thin;
      vec3 honey=tissue==46.?vec3(2.35*pathComp,.70,.016):vec3(1.58*pathComp,1.14,.085);
      float wrappedBack=clamp((.32-NoL)/1.32,0.,1.);
      if(blade) {
        // Modulate backlit glow by corrugation thickness so blade ribs stay crisp & translucent.
        float ribMask=clamp(dot(albedo,vec3(4.2,6.4,1.6)),.18,1.18);
        L+=honey*energy*membrane*ribMask*(.018+.15*wrappedBack+1.65*forwardLobe*(.22+.78*wrappedBack))
           *mix(.14,1.,lit)*ao;
        L+=vec3(.66,.68,.24)*sheenSpec*energy*.48;
        // Soft olive-emerald skylight bounce keeps left-side foreground blades richly legible.
        L+=albedo*vec3(.30,.38,.12)*energy*.16*ao;
      } else if(tissue==46.) {
        L*=mix(.16,.86,pow(NoV,1.45));
        L+=honey*energy*membrane*(.028+.16*podBack+1.82*forwardLobe*(.26+.74*podBack))
           *mix(.15,1.,lit)*ao;
        L+=vec3(1.12,.76,.22)*sheenSpec*energy*.88;
      } else {
        L+=vec3(.72*pathComp,.46,.04)*energy*membrane*(.05+.32*forwardLobe)*ao;
        L+=albedo*vec3(.30,.34,.11)*energy*.14*ao;
      }
    } else if((tissue==30. || tissue==33.) && marineDepth<22. && canyonShelf(up)<.1) {
      // Shallow sunlit reef chromatic adaptation so seagrass blades and golden-rust
      // gorgonian sea fans hold vibrant sunlit olive & warm ochre against bright sand.
      float shallow=1.-smoothstep(14.,22.,marineDepth);
      L*=mix(vec3(1.),tissue==30.?vec3(2.25,1.58,1.08):vec3(2.35,1.42,1.06),shallow);
    }
  }
  // A diver's soft fill returns colour to what is within arm's reach, as it
  // does on the bed. Below the photic zone only the lamp at the eye remains.
  float range=length(rel), eyeDepth=marineDepth+dot(rel,up);
  float fill=smoothstep(.3,2.,eyeDepth)*(1.-smoothstep(80.,150.,marineDepth))/(1.+.018*range*range);
  L+=albedo*vec3(.86,.98,1.)*workLight(rel);
  L+=fill*.68*albedo*vec3(1.,.93,.86)*(.30+.70*NoV)*ao;
  float lamp=smoothstep(80.,150.,marineDepth)/(1.+.012*range*range);
  L+=lamp*(albedo*vec3(1.25,1.,.82)*(.23+1.3*NoV)*(.55+.45*ao)+.04*pow(NoV,16.)*(1.-rough));
  if(abyssLamp>0. && marineDepth>120.) {
    vec3 lamps=spotSurface(rel,n,albedo*ao,rough,tissue==38.?vec3(.065,.057,.052):vec3(.026));
    // Thin tissue passes beam light from behind it and scatters a soft
    // rim where the surface turns away from the camera.
    if(thin>0.) lamps+=.55*thin*spotSurface(rel,-n,through*ao,1.,vec3(0));
    if(sheen>0.) {
      vec3 Ls; float beam=spotBeam(0,rel,Ls)+spotBeam(1,rel,Ls);
      lamps+=sheen*sheenTint*beam*pow(1.-NoV,3.)*(.35+.65*ao);
    }
    L=mix(L,lamps,abyssLamp*smoothstep(120.,150.,marineDepth));
  }
  return L+glow;
}
)GLSL";

enum class CameraPass { Forward, Coverage, Equal };
inline std::string foliageFragment(bool caster, bool cards, bool farCrown = false,
                                   CameraPass pass = CameraPass::Forward,
                                   bool opaqueCaster = false) {
  if (caster && opaqueCaster)
    return "#version 460 core\nvoid main(){}\n";
  if (caster) {
    if (cards) {
      return std::string("#version 460 core\nconst int slices=") +
             std::to_string(impostor::slices) + ";\n" + shellTransitionGLSL +
             R"GLSL(
layout(binding=1) uniform sampler2DArray crownNormals;
layout(binding=17) uniform sampler2DArray crownDepth;
in vec3 rel;
in vec2 cardUV;
flat in int cardLayer;
flat in float cardShed,variant,fade,opacity,monsoon;
flat in vec3 plantCentre,monsoonAxis1,monsoonAxis2;
void main() {
  vec2 gradX=dFdx(cardUV), gradY=dFdy(cardUV);
  float dice=fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))+variant));
  bool outerCrown=dot(plantCentre,plantCentre)>35000000. && dot(rel,rel)>36000000.;
  if(outerCrown && shellDice(gl_FragCoord.xy)<shellShare(length(rel))) discard;
  if(abs(fade)<1. || (!outerCrown && opacity<1.)) {
    float cut=dice, reachCut=fract(dice*7.173+variant);
    if(monsoon>0.) {
      vec3 ray=normalize(rel), centreDir=normalize(plantCentre);
      vec3 plane=ray*(dot(plantCentre,centreDir)/max(.01,dot(ray,centreDir)))-plantCentre;
      cut=clamp(.5+dot(plane,monsoonAxis1),.001,.999);
      reachCut=clamp(.5+dot(plane,monsoonAxis2),.001,.999);
    }
    if((fade>=0. && cut>=fade) || (fade<0. && cut<1.+fade) ||
       (!outerCrown && opacity<1. && reachCut>=opacity)) discard;
  }
  float texels=float(textureSize(crownDepth,0).x);
  float lod=.5*log2(max(max(dot(gradX,gradX),dot(gradY,gradY))*texels*texels,1.e-20));
  float cover=0.;
  for(int s=0;s<slices;++s) {
    float c=textureLod(crownDepth,vec3(cardUV,float(cardLayer+s)),lod).g;
    cover+=c-cover*c;
  }
  if(cover<mix(.14+.36*dice,.29,monsoon)) discard;
  if(cardShed>0. && textureLod(crownNormals,vec3(cardUV,float(cardLayer)),lod).b>.22) discard;
}
)GLSL";
    }
    return std::string("#version 460 core\n") + outlineGLSL + shellTransitionGLSL + R"GLSL(
in vec3 rel,objectMetres;
in vec2 scanUV;
flat in float vertexTissue,leafRetain,variant,fade,opacity,monsoon;
flat in vec3 plantCentre,monsoonAxis1,monsoonAxis2;
void main() {
  vec2 scanDx=dFdx(scanUV), scanDy=dFdy(scanUV);
  bool outerCrown=dot(plantCentre,plantCentre)>35000000. && dot(rel,rel)>36000000.;
  if(outerCrown && shellDice(gl_FragCoord.xy)<shellShare(length(rel))) discard;
  if(abs(fade)<1. || (!outerCrown && opacity<1.)) {
    float dice=fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))+variant));
    float cut=dice, reachCut=fract(dice*7.173+variant);
    if(monsoon>0.) {
      vec3 ray=normalize(rel), centreDir=normalize(plantCentre);
      vec3 plane=ray*(dot(plantCentre,centreDir)/max(.01,dot(ray,centreDir)))-plantCentre;
      cut=clamp(.5+dot(plane,monsoonAxis1),.001,.999);
      reachCut=clamp(.5+dot(plane,monsoonAxis2),.001,.999);
    }
    if((fade>=0. && cut>=fade) || (fade<0. && cut<1.+fade) ||
       (!outerCrown && opacity<1. && reachCut>=opacity)) discard;
  }
  if(leafRetain<1. &&
     fract(sin(dot(floor(objectMetres*1.7),vec3(17.1,43.7,71.3))+variant)*1763.7)>leafRetain) discard;
  if(leafGap(vertexTissue,scanUV,scanDx,scanDy)) discard;
}
)GLSL";
  }
  const bool shade = !caster && pass != CameraPass::Coverage;
  const bool test = pass != CameraPass::Equal;
  std::string source =
      std::string("#version 460 core\n") + (caster ? "#define CASTER\n" : "");
  if (pass == CameraPass::Coverage) source += "#define COVERAGE_ONLY\n";
  if (!test) source += "layout(early_fragment_tests) in;\n";
  if (farCrown)
    source += "#define FAR_CROWN\n";
  source +=
      cards ? "const bool cardPass=true;\n" : "const bool cardPass=false;\n";
  source += "const int slices=" + std::to_string(impostor::slices) + ";\n";
  if(farCrown) source+=crown::sampleGLSL;
  if(shade) source += seasonGridGLSL;
  source += outlineGLSL;
  if (!caster && !shade) source += "uniform bool hasScan;\n";
  if (shade)
    source += gbuffer::outputs + pbrGLSL + skyProbeGLSL + shadowGLSL + farShadowGLSL +
              terrainLightGLSL + canopy::backlitGLSL + materialGLSL +
              material_texture::stochasticGLSL +
              "uniform vec3 materialOrigin,eyeInMaterial;\n" + weatheringGLSL +
              bankHeightGLSL + waterWindowGLSL + shorelineStageGLSL +
              field::opticalShader + field::reefLensGLSL + field::columnSampler;
  return source + shellTransitionGLSL + R"GLSL(
layout(binding=0) uniform sampler2DArray crowns;
layout(binding=1) uniform sampler2DArray crownNormals;
layout(binding=17) uniform sampler2DArray crownDepth;
uniform float rainWetness;
layout(binding=3) uniform sampler2D barkColor;
layout(binding=4) uniform sampler2D barkNormal;
layout(binding=5) uniform sampler2D barkRoughness;
layout(binding=6) uniform sampler2D mossMap;
layout(binding=7) uniform sampler2D grassMap;
uniform bool hasBark,hasMoss,hasGrass;
layout(binding=14) uniform sampler2DArray groundScans;
layout(binding=15) uniform sampler2D mossyStone;
in vec3 rel,N,leaf,objectMetres;
flat in vec3 localUp;
in vec2 scanUV;
in float occlusion,groundHeight,marineDepth,barkAbove;
#ifdef FAR_CROWN
in vec3 brickPoint;
flat in vec3 brickRay;
flat in int brickSpecies;
#endif
flat in vec3 axisX,axisZ,plantCentre;
flat in float monsoon;
flat in float vertexTissue,variant,fade,opacity,plantHeight,seasonRetain;
)GLSL" + (shade ? R"GLSL(
flat in vec4 vSeasonClimate,vSeasonFlora;
flat in vec3 vDistBrack;
)GLSL" : "") + R"GLSL(
flat in ivec3 imageLayer;
flat in vec3 viewWeight;
in vec2 crownUV[3];
flat in vec2 depthSlope[3];
)GLSL" + (shade ? std::string("layout(location=0) out vec4 color;\n") + marineLightGLSL + marineGLSL : "") +
         R"GLSL(
// Isotropic LOD of a UV footprint. The atlas has no anisotropic filtering,
// so this matches textureGrad with a quarter of its address lanes.
float crownLod(vec2 dx,vec2 dy) {
  float texels=float(textureSize(crownDepth,0).x);
  return .5*log2(max(max(dot(dx,dx),dot(dy,dy))*texels*texels,1.e-20));
}
void main() {
  float tissue=cardPass?-1.:vertexTissue;
  vec2 gradX[3],gradY[3];
#ifdef FAR_CROWN
  vec3 pixelX=dFdx(brickPoint),pixelY=dFdy(brickPoint);
#endif
#if defined(CASTER) || defined(FAR_CROWN)
  const int blended=1;
#else
  const int blended=3;
#endif
  // Differentiate before testing coverage. Skipped views stay uniform per tree.
  if(cardPass) for(int i=0;i<blended;++i) {
    gradX[i]=dFdx(crownUV[i]); gradY[i]=dFdy(crownUV[i]);
  }
  vec2 scanDx=dFdx(scanUV),scanDy=dFdy(scanUV);
)GLSL" + (shade ? R"GLSL(
  vec3 dx=dFdx(rel),dy=dFdy(rel);
  float pixelSpan=max(length(dx),length(dy));
)GLSL" : "") + (test ? R"GLSL(
  float dice=0.;
  bool outerCrown=dot(rel,rel)>36000000.;
  if(cardPass || abs(fade)<1. || opacity<1. || outerCrown) {
    dice=fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))+variant));
    float cut=dice;
    float reachCut=fract(dice*7.173+variant);
    if(monsoon>0. && (abs(fade)<1. || opacity<1.)) {
      // Both draws intersect the same camera ray with the same crown plane.
      // Sweep a continuous opaque silhouette across LODs, including cards.
      vec3 ray=normalize(rel), centreDir=normalize(plantCentre);
      vec3 plane=ray*(dot(plantCentre,centreDir)/max(.01,dot(ray,centreDir)))-plantCentre;
      cut=clamp(.5+dot(plane,normalize(localUp+.55*axisX))/(2.7*plantHeight),.001,.999);
      reachCut=clamp(.5+dot(plane,normalize(axisZ+.47*localUp))/(2.7*plantHeight),.001,.999);
    }
    if(outerCrown && shellDice(gl_FragCoord.xy)<shellShare(length(rel))) discard;
    if((fade>=0. && cut>=fade) || (fade<0. && cut<1.+fade) ||
       (!outerCrown && opacity<1. && reachCut>=opacity)) discard;
  }
  if(!cardPass && leafGap(tissue,scanUV,scanDx,scanDy)) discard;
)GLSL" : "") + (!caster && test ? R"GLSL(
  if(!cardPass && tissue==30. && leaf.z>.00001 && hasScan &&
     hasOutline && textureGrad(outline,scanUV,scanDx,scanDy).r<.28) discard;
)GLSL" : "") + R"GLSL(
  vec4 atlas=vec4(0.);
  vec3 normalSum=vec3(0);
  vec2 lighting=vec2(0);
  float shadingCover=0.;
)GLSL" + (caster ? R"GLSL(
  if(cardPass) {
    // One view: the union of every slab's coverage at a shared UV. The card
    // keeps the interpolated depth; a shader depth write halves the
    // throughput of the shadow passes.
    float cover=0., lod=crownLod(gradX[0],gradY[0]);
    for(int s=0;s<slices;++s) {
      float c=textureLod(crownDepth,vec3(crownUV[0],imageLayer.x+s),lod).g;
      cover+=c-cover*c;
    }
    if(cover<mix(.14+.36*dice,.29,monsoon)) discard;
  }
)GLSL" : R"GLSL(
#if defined(FAR_CROWN)
  vec3 uv=vec3(crownUV[0],imageLayer.x);
  if(useCrownBricks){
    vec3 e=crownExtent[brickSpecies];
    vec3 halfBox=vec3(e.x,.5*(e.z-e.y),e.x);
    vec3 inv=mix(vec3(-1),vec3(1),greaterThanEqual(brickRay,vec3(0)))/max(abs(brickRay),vec3(1e-7));
    float stepSize=1./max(1e-5,length(brickRay*16./halfBox));
    // One pixel covers several voxels here. Integrate four subpixel rays,
    // then average premultiplied color, coverage and material moments.
    const vec2 offsets[4]=vec2[4](vec2(-.375,-.125),vec2(.125,-.375),
                                  vec2(-.125,.375),vec2(.375,.125));
    for(int tap=0;tap<4;++tap){
      vec3 origin=brickPoint+pixelX*offsets[tap].x+pixelY*offsets[tap].y;
      vec3 p=origin-vec3(0,.5*(e.z+e.y),0);
      vec3 a=(-halfBox-p)*inv,b=(halfBox-p)*inv;
      vec3 lo=min(a,b),hi=max(a,b);
      float front=min(hi.x,min(hi.y,hi.z)),back=max(lo.x,max(lo.y,lo.z));
      if(front<=back) continue;
      int steps=clamp(int(ceil((front-back)/stepSize)),1,56);
      float stride=(front-back)/float(steps),through=1.;
      for(int i=0;i<steps && through>.01;++i){
        CrownVoxel v=crownAt(brickSpecies,origin+brickRay*(front-(i+.5)*stride));
        float w=.25*through*v.opacity;
        atlas+=vec4(v.dye*w,w);
        normalSum+=w*v.n;
        lighting+=w*vec2(v.leaf,.68+.22*v.anisotropy);
        through*=1.-v.opacity;
      }
    }
    if(debugCrowns) atlas.rgb=atlas.a*vec3(1.,.12,.65);
    shadingCover=atlas.a;
  }else atlas=textureGrad(crowns,uv,gradX[0],gradY[0]);
)GLSL" + std::string(test ? "if(atlas.a<.14+.36*dice) discard;\n" : "") + R"GLSL(
#ifndef COVERAGE_ONLY
  if(!useCrownBricks){
  vec4 map=textureGrad(crownNormals,uv,gradX[0],gradY[0]);
  vec2 oct=map.rg/max(atlas.a,1.e-6)*2.-1.;
  normalSum=vec3(oct,1.-abs(oct.x)-abs(oct.y));
  if(normalSum.z<0.) normalSum.xy=foldOct(normalSum.xy);
  lighting=map.ba;
  shadingCover=atlas.a;
  }
#endif
#else
  if(cardPass) {
    vec3 sampleUV[3];
    vec3 coverage=vec3(0), lod;
    for(int i=0;i<3;++i) {
      if(viewWeight[i]<=0.) continue;
      vec3 uv=vec3(crownUV[i],imageLayer[i]);
      lod[i]=crownLod(gradX[i],gradY[i]);
      // Bound the entire slab's shift in screen pixels. Subpixel slabs
      // still use their own projected UV, but need no depth refinement.
      vec2 dx=gradX[i], dy=gradY[i], shift=depthSlope[i];
      float pixel=max(abs(dx.x*dy.y-dx.y*dy.x),1.e-14);
      vec2 delta=abs(vec2(shift.x*dy.y-shift.y*dy.x,dx.x*shift.y-dx.y*shift.x));
      float refine=smoothstep(.5*pixel,1.5*pixel,max(delta.x,delta.y));
      if(refine>0.) {
        vec2 depth=textureLod(crownDepth,uv,lod[i]).rg;
        if(depth.g<=0.) continue;
        // Empty texels carry zero moments. Recover the occupied depth
        // before applying parallax and leave the filter footprint stable.
        uv.xy+=shift*(depth.r/depth.g-.5)*smoothstep(0.,.5,depth.g)*refine;
      }
      sampleUV[i]=uv;
      vec4 sampleColor=textureLod(crowns,uv,lod[i]);
      coverage[i]=sampleColor.a;
      atlas+=viewWeight[i]*sampleColor;
    }
)GLSL" + (test ? "if(atlas.a<mix(.14+.36*dice,.29,monsoon)) discard;\n" : "") + R"GLSL(
#ifndef COVERAGE_ONLY
    // Minor views shade with the major views' normals. The C1 fade keeps
    // lighting continuous as a view's weight crosses the band.
    vec3 shading=viewWeight*smoothstep(vec3(.1),vec3(.2),viewWeight);
    for(int i=0;i<3;++i) {
      if(coverage[i]<=0. || shading[i]<=0.) continue;
      vec4 map=textureLod(crownNormals,sampleUV[i],lod[i]);
      // Depth/coverage carried by the refined pigment sample is the
      // normalization for filtered octahedral channels, too.
      float alpha=coverage[i];
      vec2 oct=map.rg/max(alpha,1.e-5)*2.-1.;
      vec3 local=vec3(oct,1.-abs(oct.x)-abs(oct.y));
      if(local.z<0.) local.xy=foldOct(local.xy);
      normalSum+=shading[i]*alpha*normalize(local);
      lighting+=shading[i]*map.ba;
      shadingCover+=shading[i]*alpha;
    }
#endif
  }
#endif
)GLSL") + R"GLSL(
  bool seasonalLeaf=!cardPass ? (isLeaf(tissue) || tissue==21. || tissue==11. || tissue==5.) : true;
)GLSL" + (shade ? "  SeasonPair season=SeasonPair(vSeasonClimate,vSeasonFlora);\n" : "") +
         (test ? R"GLSL(
  if(seasonalLeaf) {
    // Use the same attachment-space mask for foliage and its shadow.
    float retain=seasonRetain;
    if(retain<1.) {
      float cluster=fract(sin(dot(floor(objectMetres*1.7),vec3(17.1,43.7,71.3))+variant)*1763.7);
      // Shed clusters fetch the card's lamina mask only where they could cut.
#ifdef FAR_CROWN
      if(useCrownBricks){ if(cluster>retain && lighting.x>.22) discard; }
      else
#endif
      if(cluster>retain && (!cardPass ||
         textureLod(crownNormals,vec3(crownUV[0],imageLayer.x),crownLod(gradX[0],gradY[0])).b>.22)) discard;
    }
  }
)GLSL" : "") + (shade ? R"GLSL(
  vec3 up=localUp, view=normalize(-rel);
  vec3 n=normalize(N), albedo;
  if(!cardPass && tissue>=30.) {
    color=vec4(marineRadiance(up,view,n,tissue),1.);
    return;
  }
  bool blade=!cardPass && (isLeaf(tissue) || tissue==21.);
  bool thin=blade || tissue==20. || tissue==19. || tissue==5. || tissue==11. || tissue==26. || cardPass;
  float ao=occlusion,rough=.90,transmission=0.;
  float contact=(1.-smoothstep(.0,.45,groundHeight))*(cardPass?0.:1.);
  float barkFilm=0., mossNap=0.;
  if(cardPass) {
    vec3 local=dot(normalSum,normalSum)>1.e-10?normalize(normalSum):vec3(0,1,0);
    n=mat3(axisX,up,axisZ)*local;
    // A fragment covered only by minor views keeps open, opaque defaults.
    ao=shadingCover>1.e-4?lighting.y/shadingCover:1.;
    albedo=atlas.rgb/max(atlas.a,1.e-6)*mix(vec3(.76,.91,.84),vec3(1.33,1.12,.82),variant);
    transmission=shadingCover>1.e-4?.65*lighting.x/shadingCover:0.;
  } else {
    albedo=pigment(tissue,scanUV,scanDx,scanDy,leaf.y,tissue==1.?clamp(variant+.24*leaf.x,0.,1.):variant);
    if(blade) {
      rough=.44;
      // Side spans -1..1 across the traced midrib. Narrow petioles
      // occupy only its centre strip in the same registered scan.
      transmission=mix(.16,1.,smoothstep(.008,.14,abs(leaf.x)));
      if(hasScan) {
        rough=textureGrad(specimen,vec3(scanUV,0),scanDx,scanDy).a;
        transmission*=.24+1.18*textureGrad(specimen,vec3(scanUV,2),scanDx,scanDy).g;
      }
    }
    if(tissue==5. || tissue==11.)
      transmission=.23+.44*smoothstep(.05,.78,abs(leaf.x));
    if(tissue==5. && hasGrass)
      albedo=mix(albedo,pow(texture(grassMap,scanUV*vec2(4.,.65)).rgb,vec3(1.8)),.68);
    if(tissue==14. || tissue==17. || tissue==25. || tissue==27.) {
      vec3 chart=objectMetres;
      vec3 localN=vec3(dot(n,axisX),dot(n,up),dot(n,axisZ));
      vec2 uv=chart.xz*1.53+vec2(variant*9.,variant*7.);
      vec4 moss=texture(groundScans,vec3(uv,1));
      vec4 mossN=texture(groundScans,vec3(uv,3));
      float flank=dot(n,up);
      float cap=smoothstep(.28,.70,flank+.76*(moss.a-.45)+.12*(variant-.5));
      if(tissue==14.) cap=smoothstep(-.18,.54,flank+.68*(moss.a-.38));
      vec3 planes=pow(abs(localN),vec3(4));
      planes/=max(dot(planes,vec3(1)),1.e-6);
      vec3 st=chart*.81+variant*5.;
      vec4 stone=texture(groundScans,vec3(st.zy,2))*planes.x+
                 texture(groundScans,vec3(st.xz,2))*planes.y+
                 texture(groundScans,vec3(st.xy,2))*planes.z;
      vec3 lichen=texture(mossyStone,st.zy).rgb*planes.x+
                  texture(mossyStone,st.xz).rgb*planes.y+texture(mossyStone,st.xy).rgb*planes.z;
      float colony=smoothstep(-.014,.086,lichen.g-lichen.r+.07*(lichen.g-.4));
      cap*=mix(.17,.93,colony);
      if(tissue==14.) cap=max(cap,.62+.25*colony);
      stone.rgb=mix(stone.rgb,lichen,tissue==17.?.84:.64);
      vec4 stoneN=texture(groundScans,vec3(uv*.40,4));
      albedo=mix(pow(stone.rgb,vec3(1.90))*vec3(.92,1.02,1.04),
                 pow(moss.rgb,vec3(1.49))*mix(vec3(.90,1.08,.70),vec3(1.30,1.23,.91),variant),cap);
      if(tissue==25.) {
        // Tightly packed red leaves have dark fissures between living tips.
        float tips=smoothstep(.28,.70,.61*moss.a+.39*moss.g);
        albedo=mix(vec3(.044,.034,.017),pigment(25.,scanUV,scanDx,scanDy,0.,variant),
                   .20+.72*tips)*(.52+.71*moss.r);
        cap=.88;
      } else if(tissue==27.) {
        float crust=cap*smoothstep(.25,.65,reefNoise(chart*7.+variant*17.));
        albedo=mix(pow(stone.rgb,vec3(2.1))*vec3(.70,.72,.75),
                   vec3(.18,.19,.11)*(.5+.8*moss.g),crust);
      }
      vec2 slope=(mix(stoneN.rg,mossN.rg,cap)*2.-1.)*.85;
      vec3 perturb=axisX*slope.x+axisZ*slope.y;
      n=normalize(n+perturb-n*dot(n,perturb));
      rough=mix(stoneN.a,.97,cap);
      ao*=.80+.20*smoothstep(.12,.58,moss.a);
    }
    if(monsoon>0. && (tissue==14. || tissue==17.)) {
      vec2 litterUV=objectMetres.xz+.21*objectMetres.y+vec2(19.3,31.7)*variant;
      vec4 litter=texture(groundScans,vec3(litterUV*.83,0));
      float copper=smoothstep(.14,.36,litter.r-litter.g+.12*variant)*smoothstep(.12,.68,dot(n,up));
      float velvet=smoothstep(-.02,.11,albedo.g-albedo.r);
      albedo=mix(albedo,albedo*mix(vec3(.72,.91,.76),vec3(.41,.51,.47),velvet),monsoon);
      albedo=mix(albedo,pow(litter.rgb,vec3(2.18))*vec3(.82,.63,.49),monsoon*.86*copper);
      ao*=1.-monsoon*.23*(1.-smoothstep(.16,.66,occlusion));
    }
    if(tissue==21.) {
      albedo*=mix(vec3(.70,1.05,.91),vec3(1.15,1.21,.65),variant);
      transmission*=1.22;
    }
    if(tissue==20.) {
      vec4 leafScan=texture(groundScans,vec3(scanUV,0));
      // Bleached leaves lose chroma as the cuticle weathers.
      vec3 pigment=pow(leafScan.rgb,vec3(1.91));
      vec3 bleached=vec3(.70,.55,.32)*dot(pigment,vec3(.35,.52,.13));
      albedo=mix(pigment,bleached,smoothstep(.36,.84,variant));
      transmission=.14;
    }
    if(tissue==19.) {
      vec3 specimenColor=textureGrad(specimen,vec3(scanUV,0),scanDx,scanDy).rgb;
      float vein=.55+.85*dot(specimenColor,vec3(.23,.62,.15));
      albedo=mix(vec3(.043,.15,.043),vec3(.25,.39,.062),variant)*vein;
      transmission=.73;
    }
    if(tissue==18.) {
      albedo=mix(vec3(.09,.17,.024),vec3(.26,.38,.055),leaf.y);
      transmission=.26;
    }
    if(tissue==9. && hasMoss)
      albedo=pow(textureGrad(mossMap,scanUV*3.,scanDx*3.,scanDy*3.).rgb,vec3(1.85));
    bool bark=tissue==0. || tissue==7. || tissue==8. || tissue==16.;
    if((blade && hasScan) || (bark && hasBark)) {
      vec2 uv=bark?scanUV*vec2(.83,.51):scanUV;
      vec2 uvScale=bark?vec2(.83,.51):vec2(1);
      vec2 ux=scanDx*uvScale,uy=scanDy*uvScale;
      vec2 relief=bark?textureGrad(barkNormal,uv,ux,uy).rg:
                       textureGrad(specimen,vec3(uv,1),ux,uy).ag;
      relief=relief*2.-1.;
      vec3 t=cross(dy,n)*ux.x+cross(n,dx)*uy.x;
      vec3 b=cross(dy,n)*ux.y+cross(n,dx)*uy.y;
      float inv=inversesqrt(max(max(dot(t,t),dot(b,b)),1.e-18));
      n=normalize(n+(bark?.81:.50)*(t*relief.x+b*relief.y)*inv);
      if(bark) {
        vec3 grain=pow(textureGrad(barkColor,uv,ux,uy).rgb,vec3(1.95));
        albedo=(tissue==0. || tissue==16.)?grain:albedo*(.48+2.5*dot(grain,vec3(.3,.5,.2)));
        rough=mix(.82,.96,textureGrad(barkRoughness,uv,ux,uy).r);
        if(hasMoss && tissue==0.) {
          vec3 moss=pow(textureGrad(mossMap,scanUV*.36,scanDx*.36,scanDy*.36).rgb,vec3(1.95));
          float mossCover=smoothstep(.20,.65,dot(n,up)+.42*(1.-smoothstep(.06,.33,leaf.y))+
                                .18*sin(scanUV.x*.7+scanUV.y*.9));
          albedo=mix(albedo,moss,mossCover*.78);
        }
      }
    }
    if(monsoon>0. && (tissue==0. || tissue==16. || tissue==9.)) {
      // Follow the bole around its circumference without a cylindrical UV seam.
      // The slow meander separates the broad flutes from the finer bark splits.
      vec3 p=objectMetres;
      vec2 q=p.xz+variant*vec2(37.,71.);
      vec3 drift=growthField(.47*q+.19*p.y);
      vec2 flow=q+vec2(.58,-.43)*drift.x+vec2(.058,-.085)*p.y;
      vec3 flute=growthField(2.6*flow);
      vec3 split=growthField(10.3*flow+.84*flute.x);
      float nearDetail=1.-smoothstep(.022,.11,pixelSpan);
      // Rounded flute and split profiles. Their slope is zero on the floor of
      // each groove, so a contour never resolves as a hard printed line.
      float fluteOff=flute.x-.47, splitOff=split.x-.43;
      float hollow=exp(-fluteOff*fluteOff*95.);
      float crack=nearDetail*exp(-splitOff*splitOff*420.);
      vec2 slope=flute.yz*(-40.*fluteOff*hollow)+split.yz*(-38.*splitOff*crack);
      vec3 ridgeNormal=axisX*slope.x+axisZ*slope.y;
      n=normalize(n-monsoon*(ridgeNormal-n*dot(n,ridgeNormal)));
      float flank=dot(normalize(N),up);
      float foot=1.-smoothstep(.05,.62,p.y/max(plantHeight,.1));
      float across=smoothstep(-.38,.38,abs(dot(N,axisZ))-abs(dot(N,axisX)));
      // Centimetre tufts on the surface break each colony edge into fibres.
      vec2 surface=vec2(mix(flow.y,flow.x,across),p.y);
      float tuft=growthField(surface*vec2(23.,17.)+3.7*split.x).x;
      // A fallen log keeps its moss on the upper face; rain strips the flanks.
      float lying=1.-smoothstep(4.,9.,plantHeight);
      float growth=.74*foot+.72*flank+.85*drift.x+.42*flute.x-.15*hollow-
                   .58*lying*(1.-smoothstep(.25,.80,flank));
      float edge=mix(.17,.085,nearDetail);
      float moss=smoothstep(.96-edge,.96+edge,growth+.24*(split.x-.5)+
                            .30*nearDetail*(tuft-.5)+(tissue==9.?.25:0.));
      mossNap=monsoon*moss;
      float fibre=dot(albedo,vec3(.26,.61,.13)), pit=1.;
      // Sample the bark photograph in metres. A tall buttress has the same
      // fibre width as a small trunk. Blend the two vertical projections
      // around the bole and warp their origins along the large flutes.
      if(hasBark && nearDetail>0.) {
        vec2 scale=vec2(1.3,.84);
        vec2 uvX=vec2(flow.x+.18*flute.x,p.y+.21*drift.x)*scale;
        vec2 uvZ=vec2(flow.y-.21*flute.x,p.y-.19*drift.x)*scale;
        vec2 heightGrad=vec2(dot(dx,up),dot(dy,up));
        vec2 gxX=vec2(dot(dx,axisX),heightGrad.x)*scale,gyX=vec2(dot(dy,axisX),heightGrad.y)*scale;
        vec2 gxZ=vec2(dot(dx,axisZ),heightGrad.x)*scale,gyZ=vec2(dot(dy,axisZ),heightGrad.y)*scale;
        vec3 grainX=textureGrad(barkColor,uvX,gxX,gyX).rgb;
        vec3 grainZ=textureGrad(barkColor,uvZ,gxZ,gyZ).rgb;
        float grain=dot(mix(grainZ,grainX,across),vec3(.26,.61,.13));
        fibre=mix(fibre,grain*grain,nearDetail);
        // Furrow relief from the same photograph, in the same projection.
        vec2 relief=mix(textureGrad(barkNormal,uvZ,gxZ,gyZ).rg,
                        textureGrad(barkNormal,uvX,gxX,gyX).rg,across)*2.-1.;
        vec3 furrow=normalize(mix(axisZ,axisX,across))*relief.x+up*relief.y;
        float bite=1.18*nearDetail*(1.-.68*moss)*monsoon;
        n=normalize(n+bite*(furrow-n*dot(n,furrow)));
        pit=mix(1.,.42+.58*smoothstep(.04,.30,grain),nearDetail*(1.-moss));
      }
      vec3 wood=mix(vec3(.048,.043,.038),vec3(.26,.22,.17),smoothstep(.0,.21,fibre))*
                (.60+1.85*fibre)*(1.-.52*hollow)*(1.-.46*crack);
      // Living velvet-emerald moss cushions wrap the buttress flutes; damp furrows stay dark.
      vec3 cushion=mix(vec3(.058,.138,.020),vec3(.23,.35,.042),drift.x)*
                   (.62+1.75*fibre)*(.58+.80*split.x)*(.76+.48*tuft);
      // Water wicks up from the humus: base dampness darkens creases without crushing relief.
      float damp=foot*(.42+.32*(1.-drift.x));
      albedo=mix(albedo,mix(wood,cushion,moss)*(1.-.26*damp),monsoon);
      ao*=1.-monsoon*(1.-moss)*(1.-pit*(1.-.42*hollow-.22*crack))*.78;
      barkFilm=monsoon*(1.-moss)*(1.-hollow)*pit;
    }
    if(tissue==16.) {
      vec3 lichen=textureGrad(mossyStone,scanUV*.69+variant,scanDx*.69,scanDy*.69).rgb;
      float cap=smoothstep(.19,.60,dot(n,up)*.42+(lichen.g-lichen.r)*1.8+.38*lichen.g);
      vec3 patina=mix(pow(lichen,vec3(2.12)),pow(textureGrad(mossMap,scanUV,scanDx,scanDy).rgb,vec3(1.92)),.53);
      albedo=mix(albedo*vec3(.86,.72,.63),patina,cap*.71*(1.-monsoon));
    }
    if(tissue==26. && hasGrass) {
      vec3 straw=texture(grassMap,scanUV*vec2(2.7,.82)).rgb;
      albedo*=.31+1.28*dot(straw,vec3(.33,.46,.21));
      transmission=.21;
    }
    if(((bark && tissue!=16.) || tissue==9.) && contact>0.) {
      vec3 moss=hasMoss?pow(textureGrad(mossMap,scanUV*.58,scanDx*.58,scanDy*.58).rgb,vec3(1.9)):vec3(.060,.083,.024);
      float crevice=1.-smoothstep(.06,.45,dot(albedo,vec3(.24,.62,.14)));
      albedo=mix(albedo,mix(vec3(.040,.024,.013),moss,.32+.48*crevice),.76*contact);
    }
  }
  if(seasonalLeaf) {
    albedo=seasonPigment(albedo,season,up,0.);
    transmission*=mix(.54,1.32,season.flora.z);
    float frost=smoothstep(.006,.11,season.climate.y)*(1.-smoothstep(-1.,4.,season.climate.x));
    albedo=mix(albedo,vec3(.72,.81,.84),frost*smoothstep(.28,.87,dot(n,up))*.78);
  }
  bool mossy=tissue==0. || tissue==7. || tissue==8. || tissue==9. || tissue==14. || tissue==16. || tissue==17.;
  if(mossy) {
    // Under lying snow and frost, moss on bark, logs, stones and the floor
    // goes dormant: its green turns olive-grey and frost settles on top.
    float dormant=smoothstep(.006,.05,season.climate.y)*(1.-smoothstep(-1.,2.,season.climate.x));
    float value=dot(albedo,vec3(.27,.61,.12));
    float green=clamp((albedo.g-max(albedo.r,albedo.b))/max(value,.004)*3.,0.,1.);
    albedo=mix(albedo,value*vec3(1.06,.96,.80)*.85,dormant*green*.82);
    albedo=mix(albedo,vec3(.72,.81,.84),dormant*smoothstep(.45,.92,dot(n,up))*.55);
  }
  // Use the authored lamina normal to select its pigment before adding
  // micro-relief to the lighting normal. The atlas stores that same normal.
  float lamina=cardPass?clamp(transmission/.65,0.,1.):float(blade);
  float cuticle=monsoon*lamina;
  bool underside=dot(cuticle>0. && !cardPass?N:n,view)<0. && (!cardPass || dot(view,up)<.10);
  float nectar=monsoon*float(tissue==22. || tissue==23.);
  float pulp=smoothstep(.02,.31,scanUV.y)*(1.-smoothstep(.77,1.,scanUV.y));
  // Young protected leaves and some cohorts stay deep emerald-jade; mature
  // monsoon Vault fronds & rosettes carry velvety oxblood-burgundy undersides.
  // Each of the five horizontal scan tiles is one whole leaf. Curled
  // blades can expose a red margin even from above the crown.
  float leafId=fract(variant*17.31+clamp(floor(scanUV.x*5.),0.,4.)*.38197);
  float cohort=smoothstep(.27,.70,variant);
  float redShare=cohort*(cardPass?.70*(1.-smoothstep(-.14,.02,dot(view,up)))*
                                       (1.-smoothstep(60.,200.,length(rel))):
                                    .48+.52*smoothstep(.12,.77,leafId));
  if(cuticle>0.) {
    float value=dot(albedo,vec3(.25,.62,.13));
    vec3 tone=mix(vec3(.46,.82,1.18),vec3(.75,1.04,.72),smoothstep(.16,.58,variant));
    tone=mix(tone,vec3(1.06,1.02,.68),smoothstep(.60,.96,variant));
    float shoot=cardPass?0.:smoothstep(.60,.99,leaf.y)*smoothstep(.54,.97,leaf.z);
    vec3 jade=albedo*tone+value*vec3(.17,.21,.030)*shoot;
    vec3 crimson=value*mix(vec3(.57,.017,.077),vec3(.93,.028,.14),leafId);
    albedo=mix(albedo,underside?mix(jade,crimson,redShare):jade,cuticle);
  }
  if(nectar>0.) {
    float rib=.5+.5*cos(scanUV.x*6.283+1.2*scanUV.y);
    vec3 honey=mix(vec3(.24,.078,.010),vec3(.96,.46,.048),pulp*(.52+.48*rib));
    if(tissue==23.) honey*=.68;
    albedo=mix(albedo,honey,nectar);
  }
  vec3 position=materialOrigin+eyeInMaterial+rel;
  float brackEstuary=vDistBrack.z;
  if(brackEstuary>0. && (cardPass || blade || isLeaf(tissue) || tissue==5. || tissue==18. || tissue==19.)) {
    // Deepen Brackwater far-bank trees from bright lime to deep mossy forest green,
    // and keep riparian sedge blades natural wet olive-emerald.
    float lumB=dot(albedo,vec3(.28,.58,.14));
    vec3 mossyTree=mix(albedo*vec3(.16,.31,.20),vec3(lumB)*vec3(.16,.33,.19),.62);
    vec3 sedgeTone=mix(albedo*vec3(.56,.74,.34),vec3(lumB)*vec3(.42,.60,.24),.35);
    albedo=mix(albedo,(tissue==5. || tissue==18.)?sedgeTone:mossyTree,brackEstuary*.92);
    transmission*=1.-.65*brackEstuary;
  }
  float shoreHeight=100.;
  if(mossy || (tissue==21. && underside)) {
    shoreHeight=bankHeight(position,length(position)-WORLD_RADIUS_M);
    if(shoreHeight<4.) shoreHeight-=waterlineOffset(rel);
    if(tissue==21. && underside && shoreHeight<12.) {
      albedo=vec3(.21,.020,.038)*(.46+2.1*albedo.g);
      transmission*=.57;
    }
  }
  if(thin && underside) n=-n;
#ifdef FAR_CROWN
  // At this footprint the mean irradiance, atlas normal and transmittance
  // resolve. Subpixel weather relief and specular variation do not.
  float incidence=dot(n,sun),coverage,volumeShare,farStart;
  ForestLight stand=forestSample(rel,n);
  // The outer cascade holds terrain and structures. Its visible sun passes through the volume.
  float csm=csmShadow(rel,incidence<0.?-n:n,sun,coverage,volumeShare,farStart);
  if(csm>.001) csm*=farShadow(up,max(0.,length(position)-WORLD_RADIUS_M),sun,max(farStart,420.));
  vec3 daylight=sunColorAt(up,0.)*csm*mix(1.,stand.sunT,volumeShare);
  vec3 sky=skyIrradiance(up,up,sun);
  vec3 radiance=albedo*(stand.bounce+sky*stand.skyT*(.55+.45*max(dot(n,up),0.))*ao+
                daylight*(max(incidence,0.)+.75*transmission*max(-incidence,0.)+
                          transmission*backlitRimTint*backlitRim(-normalize(rel),n,sun)));
  float haze=(1.-exp(-length(rel)*.00034))*(.45+.45*rainWetness)*(1.-.65*brackEstuary)*(1.-.62*monsoon);
  storeMaterial(albedo,n,rough);
  color=vec4(mix(radiance,sky*vec3(.70,.85,.86),haze),1.);
#else
  bool wax=((blade || cuticle>.25) && !underside) || nectar>0. || barkFilm>.02;
  bool barkWeather=tissue==0. || tissue==7. || tissue==8. || tissue==16.;
  if(tissue!=17.) rough=wax?clamp(.21+.49*rough,.26,.62):clamp(rough,.80,.96);
  float weatherF0=1.;
  SurfaceQuery wq=SurfaceQuery(rel,n,up,max(.001,barkAbove),rel-up*barkAbove,2,1.-ao,pixelSpan);
  if(barkWeather) {
    WeatherSample weather=weatheringAt(wq);
    applyWeathering(albedo,rough,n,weatherF0,weather,2);
  } else {
    float wWet=weatheringWetOnly(wq,dx,dy);
    albedo*=1.-.18*wWet;
    rough=mix(rough,min(rough,.32),.58*wWet);
  }
  if(cuticle>0.) {
    // Scan roughness breaks the film at veins. Widen unresolved highlights
    // toward the crown-card footprint so distant foliage stays stable.
    float wetRough=.072+.11*rough+.085*smoothstep(.025,.18,pixelSpan)+
                   .50*smoothstep(.15,.60,pixelSpan);
    rough=mix(rough,underside?.72+.10*rough:wetRough,cuticle);
  }
  rough=mix(rough,.32,barkFilm*.76);
  if(nectar>0.) rough=mix(rough,.24+.14*(1.-pulp),nectar);
  if(mossy && shoreHeight<1.65) {
    float film=1.-smoothstep(.08,1.65,shoreHeight+.18*(ao-.5));
    albedo*=mix(1.,mix(.38,.55,ao),film);
    rough=mix(rough,mix(.06,.14,ao),film);
    wax=wax || film>.02;
  }
  vec4 disturbance=vec4(vDistBrack.xy,0.,0.);
  // Char the stem from the ground point beneath it, in the terrain's frame.
  vec2 fire=vec2(0);
  if(max(disturbance.x,disturbance.y)>=.002) {
    vec3 trunkLocal=eyeInMaterial+rel-up*objectMetres.y;
    fire=fireSurface(materialOrigin,trunkLocal,disturbance,pixelSpan);
    fire*=1.-smoothstep(1.,9.,max(groundHeight,barkAbove));
    albedo*=1.-.92*fire.x;
    transmission*=1.-fire.x;
  }
  float incidence=dot(n,sun),NoL=max(incidence,0.),NoV=max(dot(n,view),.015);
  vec3 sunward=thin && incidence<0.?-n:n;
  // A screen-rotated PCF disk turns high-contrast transmitted light into
  // black pinholes. Keep its penumbra attached to the same leaf as it moves.
  float shadowTurn=cuticle>0.?6.2831853*variant:csmScreenAngle();
  float coverage,volumeShare,farStart;
  float lit=csmShadowAngle(rel,sunward,sun,shadowTurn,coverage,volumeShare,farStart);
  if(lit>.001)
    lit*=farShadow(up,max(0.,length(position)-WORLD_RADIUS_M),sun,max(farStart,420.));
  ForestLight stand=forestSample(rel,n);
  vec3 sunCol=sunColorAt(up,0.);
  vec3 direct=sunCol*lit*mix(1.,stand.sunT,volumeShare);
  vec3 H=normalize(sun+view);
  float alpha=rough*rough;
  vec3 f0=vec3(.027*weatherF0);
  f0=mix(f0,vec3(.052),max(underside?0.:cuticle,nectar));
  vec3 F=wax?fresnelSchlick(f0,max(dot(view,H),0.)):vec3(0);
  vec3 spec=(wax && NoL>0. && lit>.0001)?distributionGGX(max(dot(n,H),0.),alpha)*visibilityGGX(NoV,NoL,alpha)*F:vec3(0);
  float opening=pow(clamp(ao,.18,1.),1.22+.24*monsoon)*(1.-mix(.48,.62,monsoon)*contact);
  if(cardPass && monsoon>.01)
    opening*=mix(1.,.84+.16*smoothstep(.24,.88,ao),monsoon);
  vec3 skylight=skyIrradiance(n,up,sun);
  vec3 reflected=vec3(0), skyRefl=vec3(0);
  bool haveRefl=false;
  vec3 sky;
  if(wax) {
    reflected=reflect(-view,n);
    skyRefl=skyReflection(reflected,up,sun,rough);
    haveRefl=true;
    float occ=opening*stand.skyT;
    vec2 dfg=textureLod(iblBRDF,vec2(clamp(dot(n,view),1e-4,1.),rough),0.).rg;
    vec3 mirror=f0*dfg.x+dfg.y;
    float nvA=clamp(dot(n,view),1e-4,1.);
    float specular=clamp(pow(nvA+occ,exp2(-16.*rough-1.))-1.+occ,0.,1.);
    sky=albedo*(1.-mirror)*skylight*occ+mirror*nightMirror(skyRefl,up)*specular;
  } else {
    sky=albedo*skylight*opening*stand.skyT;
  }
  float distRel=length(rel);
  float haze=(1.-exp(-distRel*.00034))*(.45+.45*rainWetness)*(1.-.65*brackEstuary)*(1.-.68*monsoon);
  vec3 upSky=(mossNap>0. || haze>0.)?skyIrradiance(up,up,sun):vec3(0);
  // Moss fibres intercept skylight across the whole upper hemisphere. A
  // velvet flank stays legible in shade while its damp fissures stay dark.
  if(mossNap>0.) {
    float wrap=.44+.56*max(dot(n,up),0.);
    vec3 incident=upSky*1.32;
    if(pixelSpan<.09) {
      float gap=canopyOpening(rel,up,sun);
      incident+=sunCol*vec3(1.12,.96,.68)*(.22+.68*gap)*(1.-smoothstep(.035,.09,pixelSpan));
    }
    sky+=albedo*incident*mossNap*wrap*(.42+.58*ao);
  }
  if((barkFilm>0. || mossNap>0.) && pixelSpan<.09) {
    // Broad cathedral sunbeams scatter warm dappled light onto exposed bark
    // ridges & moss naps while deep bark splits stay richly shadowed.
    float ridgeOpen=pow(clamp(ao,.15,1.),1.45)*(1.-smoothstep(.035,.09,pixelSpan));
    float rimCatch=.32+.68*pow(1.-NoV,1.8);
    sky+=albedo*(sunCol*vec3(1.08,.94,.70)*(.34*monsoon+.26*mossNap)+upSky*.28*monsoon)*ridgeOpen*rimCatch;
  }
  if(cuticle>.01 && !underside && pixelSpan<.08) {
    if(!haveRefl) {
      reflected=reflect(-view,n);
      skyRefl=skyReflection(reflected,up,sun,rough);
    }
    float aperture=smoothstep(.29,.76,dot(reflected,up))*(1.-smoothstep(.025,.08,pixelSpan));
    vec3 mirror=fresnelSchlick(f0,NoV)*skyRefl;
    sky+=mirror*aperture*cuticle*ao*(1.-stand.skyT);
  }
  sky+=albedo*opening*(stand.bounce+.24*transmission*stand.skyT*skylight);
  vec3 transLight=vec3(0);
  if(transmission>0. && lit>.0001) {
    float back=pow(max(-incidence,0.),.8);
    float forward=pow(max(dot(view,-sun),0.),4.);
    vec3 chlorophyll=pow(max(albedo,vec3(0)),vec3(.63,.67,.87))*vec3(1.33,1.65,.54);
    if(cuticle>0.) {
      float dye=pow(max(.002,dot(albedo,vec3(.28,.62,.10))),.62);
      vec3 scatter=underside?mix(vec3(.62,1.26,.34),vec3(.94,.045,.15),redShare):
                            vec3(.68,1.32,.36);
      chlorophyll=mix(chlorophyll,dye*scatter,cuticle);
    }
    transLight=chlorophyll*transmission*(back*(1.18+2.28*forward)+.18*forward+
                                         backlitRimTint*backlitRim(view,n,sun));
  }
  vec3 radiance=sky+direct*(NoL*(albedo*(wax?1.-F:vec3(1))+PI*spec)+transLight)*(.67+.33*ao);
  if(nectar>0.) {
    float facing=max(dot(n,view),0.);
    float core=(.18+.82*pulp)*(tissue==23.?.38:1.)*(.48+.52*facing);
    float shade=1.-lit*NoL;
    float rim=(1.-facing)*(1.-facing);
    float backlit=pow(max(dot(view,-sun),0.),2.2);
    radiance+=nectar*(.45+.55*pulp)*rim*vec3(1.12,.52,.048)*
              (skylight*1.35+1.10*direct*(.48+.52*backlit));
    radiance+=nectar*core*(vec3(.62,.26,.024)*(.35+.65*shade)+
              direct*vec3(.96,.44,.044)*(.24+.76*max(-incidence,0.)+1.15*backlit));
  }
  radiance+=vec3(.7,.075,.004)*fire.y;
  radiance+=headlampSurface(rel,n,view,albedo,rough,f0);
  if(nightWeight>0.) {
    // Crisp moonlight sheen on waxy nocturnal jungle fronds & translucent backlit rim.
    float m1Vis=smoothstep(-.02,.06,dot(up,moonDirection));
    if(m1Vis>0. && wax) {
      vec3 Hm=normalize(moonDirection+view);
      float NoLm=max(dot(n,moonDirection),0.);
      float mSpec=distributionGGX(max(dot(n,Hm),0.),alpha)*visibilityGGX(NoV,NoLm,alpha);
      radiance+=moonLight*m1Vis*NoLm*PI*mSpec*fresnelSchlick(f0,max(dot(view,Hm),0.))*(.55+.45*ao)*stand.skyT;
    }
    // Delicate nocturnal bioluminescent shelf/bracket fungi (tissue 13) &
    // humid understory micro-spores nestled near the shaded jungle floor.
    if(tissue==13.) {
      float capGlow=smoothstep(.62,.94,leaf.x);
      float rim=pow(1.-NoV,1.8);
      radiance+=vec3(.07,.78,.56)*nightWeight*capGlow*(.45+.55*rim);
    } else if(monsoon>.25 && groundHeight<2.6) {
      float hBio=fract(sin(dot(floor(position*2.4),vec3(127.1,311.7,74.7)))*43758.5453);
      float cluster=smoothstep(.88,.98,hBio)*smoothstep(2.6,.2,groundHeight)*smoothstep(.25,.75,monsoon);
      float leafVeins=smoothstep(.66,.95,leaf.x)*(1.-smoothstep(18.,75.,distRel));
      radiance+=mix(vec3(.06,.74,.58),vec3(.24,.88,.48),fract(hBio*19.3))*
                (nightWeight*cluster*leafVeins*.36);
    }
  }
  storeMaterial(albedo,n,rough);
  color=vec4(mix(radiance,upSky*vec3(.70,.85,.86),haze),1.);
#endif
)GLSL" : "") + "}\n";
}
} // namespace planet::flora
