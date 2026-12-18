#pragma once
#include "canopy_light.hpp"
#include "flight_shader.hpp"
#include "fur_system.hpp"
#include "weather.hpp"
#include "water.hpp"
#include "vault_light.hpp"
#include "root_vault_materials.hpp"
#include <string>
// Scene coordinates are metres. Lighting is evaluated in linear space and transferred to sRGB once.
inline const std::string vertexSource=std::string("#version 330 core\n")+creekGridSampling+R"GLSL(
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in vec2 texcoord;
layout(location=3) in float material;
layout(location=4) in vec2 meshUV;
layout(location=5) in vec4 furData;
uniform mat4 uVP,uLight; uniform float uClipWaterSide; uniform vec3 uFeederPivot;
uniform float uTime,uWind,uFlex,uWaterPass; uniform vec3 uMaterialFlex;
out vec3 wPos,wNormal,plantRest;
out vec2 uv;
out float reliefWeight;
out vec4 shadowCoord;
flat out int kind;
)GLSL"+runnerPose+fur_system::vertexGLSL+R"GLSL(
void main(){
 vec3 p=position,n=normal;
 vec3 groom=furData.yzw;
 kind=int(material+.5);uv=texcoord;vMeshUV=meshUV;
 if(kind>=70 && kind<=74) {
   poseRunner(p,n,groom,kind,furData);
 }
 reliefWeight=4.*(material-float(kind));
 if(kind>=25 && kind<=29) {
   if(kind==26 || kind==28) {
     vec3 offset=p-uFeederPivot;
     float angle=sign(offset.z)*(.44*sin(uTime*20.)+.10*sin(uTime*40.+.7));
     float c=cos(angle),s=sin(angle);
     mat2 flap=mat2(c,s,-s,c);
     p.yz=uFeederPivot.yz+flap*offset.yz;
     n.yz=flap*n.yz;
   }
   p+=vec3(.004*cos(uTime*3.),.007*sin(uTime*4.),.003*sin(uTime*2.));
 }
 bool scannedLeaf=kind>=52 && kind<=55;
 bool forestAxis=kind==8||kind==59||kind==60||kind==62;
 if(scannedLeaf||forestAxis||kind==61||kind==1||kind==2||kind==5||kind==10||kind==12||kind==13||kind==20||kind==22||kind==23){
   float w=(scannedLeaf||forestAxis||kind==23)?reliefWeight:clamp(uv.y,0.,1.);
   if(kind==10 && uv.x>=4. && uv.x<6.) w=1.;
   float phase=dot(p.xz,vec2(1.4,.4));
   float gust=.5+.5*sin(uTime*1.55-1.15);
   float lateral=(.026+.10*gust+.028*sin(4.8*uTime+phase))*uWind*uFlex;
   float bend=w*w*lateral*(kind==1?uMaterialFlex.y:(kind==2||scannedLeaf)?uMaterialFlex.z:1.);
   if(kind==5)bend*=.50;
   if(forestAxis)bend*=.31;
   if(kind==10)bend*=.18;
   if(kind==12||kind==61)bend*=.21;
   if(kind==13)bend*=.045;
   if(kind==20||kind==23)bend*=.13;
   if(kind==22)bend*=.025;
   p+=vec3(bend,-.16*bend,.42*bend);
   n=normalize(n+vec3(-bend*.45,bend*.3,-bend*.2));
 }
 float interfaceY=-2.8;
 vec2 creekCoord=creekUV(p.xz);
 if((kind==9 || uWaterPass>.5) && creekContains(creekCoord)) {
   vec4 state=creekState(creekCoord);
   if(kind==9) p.y=state.r;
   if(state.a>=-.5) interfaceY=state.r;
   // Dry banks still appear in the reflected view.
   else if(kind!=9) interfaceY=min(interfaceY,p.y-.01);
 }
 gl_ClipDistance[0]=uClipWaterSide*(p.y-interfaceY);
 plantRest=position;wPos=p;wNormal=n;shadowCoord=uLight*vec4(p,1.);gl_Position=uVP*vec4(p,1.);
})GLSL";
inline const char* sceneVert=vertexSource.c_str();
// Leaf silhouettes come from the mesh in both passes. Only the forest-floor
// transition needs a coverage mask. Rest coordinates anchor its patches and
// the living leaf materials as the canopy moves.
inline constexpr char forestCoverage[] = R"GLSL(
in vec3 plantRest;
in vec2 uv;
flat in int kind;

float duffGrain(vec2 p) {
    vec2 cell=floor(p), f=fract(p);
    f=f*f*(3.-2.*f);
    float k=dot(cell,vec2(19.,149.));
    vec4 h=fract(sin(k+vec4(0.,19.,149.,168.))*27483.41);
    return mix(mix(h.x,h.y,f.x),mix(h.z,h.w,f.x),f.y);
}

uniform float uTreeCut;
void trimForestCover() {
    if(uTreeCut!=0.) {
        // Complementary screen-door coverage in color, water and shadow maps.
        ivec2 p=ivec2(gl_FragCoord.xy);
        int order=0;
        for(int k=0;k<3;++k) {
            int x=(p.x>>k)&1,y=(p.y>>k)&1;
            order=4*order+2*(x^y)+y;
        }
        float rank=(float(order)+.5)/64.;
        if(uTreeCut>0. ? rank>=uTreeCut : rank< -uTreeCut) discard;
    }
    if(kind==14) {
        float patch=.54*duffGrain(plantRest.xz*2.8)+.31*duffGrain(plantRest.xz*14.)+.15*duffGrain(plantRest.xz*44.);
        if(uv.x<.16+.69*patch) discard;
    }
}
)GLSL";
inline const std::string shadowSource = std::string("#version 330 core\n")+forestCoverage+R"GLSL(
void main(){trimForestCover();}
)GLSL";
inline const char* shadowFrag=shadowSource.c_str();
inline const std::string sceneSource = std::string("#version 330 core\n") + creekGridSampling + weatherField + waterMedium + canopy_light::shader + forestCoverage + R"GLSL(
in vec3 wPos,wNormal; in vec4 shadowCoord; in float reliefWeight;
out vec4 outColor;
uniform sampler2D rock,stem,blade,rockNormal,shadowMap;
uniform sampler2DArray bark,buttressBark,woodOrLeafPack;
uniform sampler2DArray habitatMaps;
uniform sampler2D waterReflection,meadow;
uniform float uFissured,uHasWood,uHasLeafScan,uHasCrownScan;
uniform float uHasBark,uHasBarkNormal,uHasBarkRoughness,uHasMeadow,uHasDuff;
uniform vec2 uViewport;
uniform float uRoughness,uHasNormal,uHasRough;uniform vec3 uMaterialRoughness;
)GLSL" + vaultAtmosphere + waterSurface + R"GLSL(
float shadow(vec3 N){
 vec3 p=shadowCoord.xyz/shadowCoord.w*.5+.5;
 if(any(lessThan(p,vec3(0)))||any(greaterThan(p,vec3(1))))return 1.;
 float bias=.00023+.0011*(1.-abs(dot(N,uSun))),s=0.;vec2 t=1./vec2(textureSize(shadowMap,0));
 if(uVault>.5) {
   // Parallel rays from the edges of the solar disc separate with distance
   // behind a blocker. Use the light projection to convert depth to metres.
   const vec2 disk[8]=vec2[8](vec2(.18,.09),vec2(-.35,.26),vec2(.06,-.54),
       vec2(.44,.44),vec2(-.69,-.14),vec2(.66,-.49),vec2(-.21,.87),vec2(-.40,-.86));
   float span=2./length(vec3(uLight[0].x,uLight[1].x,uLight[2].x));
   float depthSpan=2./length(vec3(uLight[0].z,uLight[1].z,uLight[2].z));
   vec3 dx=dFdx(p),dy=dFdy(p);
   float det=dx.x*dy.y-dx.y*dy.x;
   vec2 slope=abs(det)>1.e-12?vec2(dx.z*dy.y-dy.z*dx.y,dx.x*dy.z-dy.x*dx.z)/det:vec2(0.);
   slope=clamp(slope,vec2(-2.),vec2(2.));
   float reach=max(2.*t.x,.00465*24./span);
   float gap=0.,hits=0.;
   for(int i=0;i<8;i++){
     vec2 offset=disk[i]*reach;
     float sep=(p.z+dot(slope,offset)-texture(shadowMap,p.xy+offset).r)*depthSpan;
     if(sep>.035){gap+=sep;hits+=1.;}
   }
   float radius=clamp(.00465*gap/max(1.,hits)/span,t.x*.68,7.*t.x);
   ivec2 limit=textureSize(shadowMap,0)-1;
   float visibility=0.;
   for(int i=0;i<8;i++){
     vec2 uv=p.xy+disk[i]*radius;
     vec2 q=uv/t-.5; ivec2 base=ivec2(floor(q)); vec2 f=fract(q);
     vec2 uv0=(vec2(base)+.5)*t-p.xy;
     float z=p.z+dot(slope,uv0)-.009/depthSpan;
     vec4 surface=z+vec4(0.,slope.x*t.x,slope.y*t.y,dot(slope,t));
     vec4 blockers=vec4(texelFetch(shadowMap,clamp(base,ivec2(0),limit),0).r,
         texelFetch(shadowMap,clamp(base+ivec2(1,0),ivec2(0),limit),0).r,
         texelFetch(shadowMap,clamp(base+ivec2(0,1),ivec2(0),limit),0).r,
         texelFetch(shadowMap,clamp(base+ivec2(1),ivec2(0),limit),0).r);
     vec4 lit=step(surface,blockers);
     visibility+=mix(mix(lit.x,lit.y,f.x),mix(lit.z,lit.w,f.x),f.y);
   }
   return visibility*.125;
 }
 for(int x=-1;x<=1;x++)for(int y=-1;y<=1;y++)s+=float(p.z-bias<=texture(shadowMap,p.xy+t*vec2(x,y)*1.35).r);
 return s/9.;
}
float stoneHash(vec2 p){return fract(sin(dot(p,vec2(41.15,289.72)))*41917.81);}
float stoneNoise(vec2 p){
 vec2 cell=floor(p),f=fract(p);f=f*f*(3.-2.*f);
 return mix(mix(stoneHash(cell),stoneHash(cell+vec2(1,0)),f.x),mix(stoneHash(cell+vec2(0,1)),stoneHash(cell+vec2(1,1)),f.x),f.y);
}
vec3 stonePatch(vec2 p){
 // Offset neighboring patches irregularly to keep scanned features from repeating in rows.
 float mask=stoneNoise(p*.52);
 vec2 q=mat2(.883,.469,-.469,.883)*p*.77+vec2(4.13,1.72);
 return mix(texture(rock,p).rgb,texture(rock,q).rgb,smoothstep(.16,.82,mask));
}
vec3 triplanar(vec3 p,vec3 norm){
 vec3 w=pow(abs(norm),vec3(4.));w/=max(.001,w.x+w.y+w.z);
 return stonePatch(p.zy)*w.x+stonePatch(p.xz)*w.y+stonePatch(p.xy)*w.z;
}
vec3 bumpNormal(vec3 n,vec3 normalMap){
 vec3 dp1=dFdx(wPos),dp2=dFdy(wPos);vec2 du1=dFdx(uv),du2=dFdy(uv);
 vec3 e1=cross(dp2,n),e2=cross(n,dp1),T=e1*du1.x+e2*du2.x,B=e1*du1.y+e2*du2.y;
 float scale=inversesqrt(max(max(dot(T,T),dot(B,B)),1e-12));return normalize(T*scale*normalMap.x+B*scale*normalMap.y+n*normalMap.z);
}
// Recover the scan's tangent axes from the actual cylindrical or curved limb
// UV chart. The sign test also handles mirrored charts and the reflection pass.
vec3 registeredNormal(vec2 chart,vec3 n,vec3 sampleNormal) {
    vec3 ex=dFdx(wPos),ey=dFdy(wPos);
    vec2 stx=dFdx(chart),sty=dFdy(chart);
    float det=stx.x*sty.y-stx.y*sty.x;
    vec3 tangent=(ex*sty.y-ey*stx.y)*sign(det);
    tangent-=n*dot(tangent,n);
    float length2=dot(tangent,tangent);
    if(length2<1e-18) return n;
    tangent*=inversesqrt(length2);
    vec3 bitangent=cross(n,tangent);
    vec3 chartB=(ey*stx.x-ex*sty.x)*sign(det);
    bitangent*=sign(dot(bitangent,chartB));
    return normalize(mat3(tangent,bitangent,n)*sampleNormal);
}

vec3 registeredNormal(vec3 n,vec3 sampleNormal) {
    return registeredNormal(uv,n,sampleNormal);
}

// Each quadrant is a petiole-to-tip chart, extended eight texels across its
// boundary. Fade anatomy as a whole leaf shrinks to a few screen pixels.
void applyLeafScan(int specimen,vec2 chart,float strength,inout vec3 n,
                   inout vec3 color,inout float rough,inout float transmission) {
    if(textureSize(habitatMaps,0).z<3) return;
    vec2 dx=dFdx(chart),dy=dFdy(chart);
    float resolved=1.-smoothstep(.06,.30,max(length(dx),length(dy)));
    float weight=strength*resolved;
    vec2 cell=vec2(specimen%2,specimen/2);
    vec2 st=.5*(cell+(8.5+495.*clamp(chart,0.,1.))/512.);
    vec4 pigment=textureGrad(habitatMaps,vec3(st,1.),dx*(495./1024.),dy*(495./1024.));
    vec4 surface=textureGrad(habitatMaps,vec3(st,2.),dx*(495./1024.),dy*(495./1024.));
    color*=mix(vec3(1.),2.*pigment.rgb,weight);
    rough=clamp(rough+weight*(pigment.a-.5)*.50,.12,.98);
    vec2 slope=(surface.rg*2.-1.)*weight*.67;
    n=registeredNormal(chart,n,vec3(slope,sqrt(max(.02,1.-dot(slope,slope)))));
    transmission*=mix(1.,surface.b*2.,weight);
}

vec3 reliefNormal(vec3 n,float height) {
    vec3 ex=dFdx(wPos),ey=dFdy(wPos);
    vec3 tx=cross(ey,n),ty=cross(n,ex);
    float det=dot(ex,tx);
    if(abs(det)<1e-14) return n;
    vec3 slope=(tx*dFdx(height)+ty*dFdy(height))/det;
    return normalize(n-slope);
}

// Pairs emerge at different points on each side of the midrib. Some split
// once; fine lines taper before the blade margin and disappear at distance.
float veinLine(float distanceToLine, float width, float footprint) {
    return 1.-smoothstep(width*.42,width+footprint,abs(distanceToLine));
}
vec2 lateralVeins(float v,float span,float side,float identity) {
    float index=floor((v-span*.235)*9.);
    float footprint=max(.0006,fwidth(v)+.27*fwidth(span));
    float mainVein=0., branchVein=0.;
    for(int j=-1;j<=1;j++) {
        float node=index+float(j);
        vec3 sampleAt=vec3(node*7.37,side*3.7+identity,9.45);
        float interval=airNoise(sampleAt), tilt=airNoise(sampleAt+19.17);
        float start=(node+.12+.74*interval)/9.;
        if(start<.035 || start>.96) continue;
        float bow=span*(.35-tilt*.25);
        float axis=start+span*(.142+.172*tilt)+span*bow;
        float width=mix(.0034,.0008,smoothstep(0.,.48,span))*(.70+.55*interval);
        float taper=1.-smoothstep(.27+.12*tilt,.49,span);
        mainVein=max(mainVein,veinLine(v-axis,width,footprint)*taper);
        float branchStart=.07+.17*tilt;
        float reach=max(0.,span-branchStart);
        float forkAxis=axis+reach*(.12+.24*interval);
        float joint=smoothstep(branchStart,branchStart+.03,span);
        float fork=veinLine(v-forkAxis,width*.46,footprint)*joint*taper*interval;
        branchVein=max(branchVein,fork);
    }
    return vec2(mainVein,branchVein)*(1.-smoothstep(.006,.026,footprint));
}

void shadePinna(bool upper,inout vec3 n,out vec3 color,out float rough,out float transmission) {
    float v=uv.y, side=step(.5,uv.x), span=abs(uv.x-.5);
    float identity=dot(plantRest,vec3(.119,.097,.134));
    vec2 vein=lateralVeins(v,span,side,identity);
    float centralWidth=mix(.018,.003,smoothstep(.05,.96,v));
    float midrib=veinLine(span,centralWidth,max(.0008,fwidth(uv.x)))*
                 (1.-smoothstep(.79,.995,v));
    float maturity=airNoise(plantRest*.49+vec3(.7,4.1,12.));
    float hydration=airNoise(plantRest*vec3(2.1,1.8,2.4)+vec3(2.,.3,5.));
    float fleck=airNoise(plantRest*vec3(48.,41.,67.));
    float dryPatch=airNoise(plantRest*4.1+vec3(8.3,3.4,7.2));
    float film=airNoise(plantRest*12.7+vec3(4.1,2.,8.3));
    float lamina=.52*hydration+.34*film+.14*fleck;
    float marginStress=smoothstep(.30,.49,span)*smoothstep(.46,.81,dryPatch);
    float tipStress=smoothstep(.78,.99,v)*smoothstep(.45,.74,maturity);
    float dry=kind==13?1.:clamp(.53*marginStress+.41*tipStress,0.,1.);
    // Mature blades carry darker islands between lateral veins. Cuticle grain
    // changes gloss more than color. The underside scatters through pale tissue.
    vec3 chlorophyll=mix(vec3(.154,.268,.165),vec3(.356,.457,.219),.67*maturity+.33*hydration);
    if(kind==61) chlorophyll=mix(vec3(.345,.439,.198),vec3(.486,.556,.257),film);
    if(!upper) chlorophyll=mix(chlorophyll,vec3(.37,.404,.254),.33);
    float ochre=smoothstep(.24,.77,.46*hydration+.31*dryPatch+.23*film);
    vec3 old=mix(vec3(.218,.156,.089),vec3(.481,.391,.239),ochre);
    color=mix(chlorophyll,old,dry);
    color*=.90+.20*lamina;
    // Patches of thinning tissue tend to remain dark along the better supplied veins.
    float worn=marginStress*smoothstep(.41,.73,film)*(1.-vein.x)*smoothstep(.02,.23,span);
    color=mix(color,color*vec3(1.14,.94,.79),worn);
    color+=vec3(.061,.057,.026)*midrib+
           vec3(.032,.032,.017)*(vein.x+.34*vein.y)*(upper?.76:1.);
    // On a fertile hart's-tongue frond, narrow ochre sori run in oblique
    // pairs beside the veins. Keep immature blades and the upper face clear.
    float sporeRows=(v-.33*span-.12*span*span)*18.+side*.28+.21*sin(v*18.+identity)+.11*(film-.5);
    float footprint=fwidth(sporeRows);
    float line=abs(fract(sporeRows+.5)-.5);
    float sori=(1.-smoothstep(.024,.070+footprint,line))*(1.-smoothstep(.09,.48,footprint));
    sori*=smoothstep(.11+.08*film,.22+.06*film,span)*(1.-smoothstep(.31+.08*hydration,.43+.06*hydration,span))*smoothstep(.16,.38,v)*
          (1.-smoothstep(.78,.93,v))*smoothstep(.30,.65,maturity);
    if(upper || kind==61) sori=0.;
    color=mix(color,mix(vec3(.338,.232,.103),vec3(.577,.397,.175),fleck),sori*.76);
    float height=.00053*sori+(upper?.00048:.00182)*midrib+
                 (upper?-.00020:.00054)*(vein.x+.33*vein.y)+.00012*film+.000065*fleck;
    n=reliefNormal(n,height);
    rough=mix(upper?.39:.695,.82,dry)+.085*(hydration-.5)+.031*(fleck-.5);
    // Thin scuffed tissue brightens between ribs. The midrib and both orders
    // of lateral veins interrupt transmitted light across the same surface.
    float tissue=mix(.59,.91,lamina)+.17*worn;
    float ribBlock=max(.74*midrib,max(.43*vein.x,.21*vein.y));
    transmission=tissue*(1.-ribBlock)*(1.-.72*dry)*(1.-.72*sori);
    applyLeafScan(1,uv,kind==13?.43:.92,n,color,rough,transmission);
}

vec3 forestLitter(vec2 ground) {
    vec2 meters=ground/1.26;
    float patch=stoneNoise(ground*.59);
    vec2 turned=mat2(.82,-.572,.572,.82)*meters+vec2(1.7,5.4);
    vec3 litter=mix(texture(habitatMaps,vec3(meters,0.)).rgb,texture(habitatMaps,vec3(turned,0.)).rgb,smoothstep(.24,.76,patch));
    return litter*mix(vec3(.63,.67,.56),vec3(.84,.78,.60),patch);
}
vec3 display(vec3 c){return pow(clamp((c*(2.51*c+.03))/(c*(2.43*c+.59)+.14),0.,1.),vec3(1./2.2));}
vec3 mistOverLand(vec3 color) {
    vec3 toPoint=wPos-uEye;
    float distanceToPoint=length(toPoint);
    vec3 ray=toPoint/max(.001,distanceToPoint);
    vec3 airColor=mix(vec3(.51,.57,.605),stormHorizon(ray),.26);
    float extinction=distanceToPoint*.00048;
    // Sample a short, stratified line integral through shoreline and peak mist.
    // Unequal intervals give nearby islands of grass full contrast.
    for(int i=0;i<7;i++) {
        float a=float(i)/7.,b=float(i+1)/7.;
        vec3 p=uEye+toPoint*(.5*(a*a+b*b));
        extinction+=valleyMist(p)*distanceToPoint*(b*b-a*a);
    }
    return mix(color,airColor,1.-exp(-extinction));
}
)GLSL" + root_vault_materials::shader + vaultSurface + R"GLSL(
float windExposure() {
    return stoneNoise(wPos.xz*.077+vec2(wPos.y*.083,2.));
}
)GLSL"+fur_system::fragmentGLSL+runnerMaterial+R"GLSL(
void main(){
    vec3 N=normalize(wNormal),V=normalize(uEye-wPos);
    trimForestCover();
    bool pinna=kind==12||kind==13;
    bool scannedLeaf=kind>=52 && kind<=55;
    bool coastTissue=kind==5||kind==8||kind==10||kind==59||kind==61||pinna;
    bool leaf=scannedLeaf||kind==2||coastTissue||kind==20||kind==22||kind==23;
    bool upper=dot(N,V)>=0.;
    if (!upper && leaf) N=-N;
    float leafTransmission=0.;
    vec3 transmittedColor=vec3(0.);
    vec3 tex; float rough=.8;
    if(uVault>.5 && kind==9) {
        vec2 gridUV=creekUV(wPos.xz);
        bool simulated=creekContains(gridUV);
        vec4 state=vec4(seaHeight,0.,0.,0.);
        vec2 slope=vec2(0.);
        if(simulated) {
            state=creekState(gridUV);
            if(state.a<-.5) discard;
            slope=creekSurfaceSlope(gridUV,state);
        }
        if(uVaultClay>.5)
            outColor=vec4(vaultShade(wPos,normalize(vec3(-slope.x,1.,-slope.y)),V,vec3(.31),.83,0.),0.);
        else
            outColor=vec4(vaultCreek(wPos,V,slope,state,simulated),0.);
        return;
    }
    if(uVault>.5 && kind==15 && creekContains(creekUV(wPos.xz))) discard;
    if(uVault>.5 && uVaultClay>.5) {
        vec3 shaded=vaultShade(wPos,N,V,vec3(.31),.83,0.);
        outColor=vec4(shaded,contactShare);
        return;
    }
    if(kind>=70 && kind<=74) {
        runnerSurface(kind,plantRest,uv,vMeshUV,N,V,tex,rough,leafTransmission,transmittedColor);
    } else if(kind==77) {
        tex=vec3(.82,.79,.64);
    } else if(kind==76) {
        vec2 cut=uv*vec2(1.,1.42)+vec2(.28,-.43);
        float rings=.5+.5*sin(71.*length(cut)+3.*stoneNoise(uv*4.));
        float split=abs(sin(8.*atan(cut.y,cut.x)+.5*stoneNoise(uv*11.)));
        tex=mix(vec3(.36,.32,.238),vec3(.66,.57,.433),.15*rings+.48*stoneNoise(uv*19.)+.22*stoneNoise(uv*107.));
        tex*=.76+.24*smoothstep(.004,.038,split);
    } else if(uVault>.5 && kind>=19 && kind<=24) {
        rootVaultBankMaterial(kind,plantRest,uv,upper,N,tex,rough,leafTransmission);
    } else if(uVault>.5 && kind==48) {
        // Cut earth shows bedding on its vertical face and a darker damp toe.
        vec2 face=vec2(plantRest.z+.22*plantRest.x,plantRest.y);
        vec3 grain=texture(rock,face*vec2(.81,1.43)).rgb;
        float pocket=airNoise(plantRest*7.);
        float beds=sin(28.*face.y+1.28*sin(face.x*2.8)+1.8*pocket);
        float wet=1.-smoothstep(seaHeight+.03,seaHeight+.75,plantRest.y);
        float grit=dot(grain,vec3(.21,.72,.07));
        if(uLitterLayer>=0.) {
            vaultEarth(plantRest,N,tex,N);
            tex*=(.96+.075*beds)*(1.-.31*wet);
        } else {
            vec3 loam=uHasDuff>.5?texture(habitatMaps,vec3(face*vec2(1.46,2.12),0.)).rgb:grain;
            float grains=dot(loam,vec3(.21,.72,.07));
            tex=mix(vec3(.31,.246,.19)*(.43+1.5*grains),loam*vec3(.74,.68,.53),.29)
                *(.67+.51*grit+.21*pocket+.07*beds)*(1.-.31*wet);
            N=reliefNormal(N,.0034*grit+.0015*beds+.003*grains);
        }
        rough=mix(.89,.48,wet);
    } else if(uVault>.5 && kind==15) {
        vec2 flow=wPos.xz-vec2(0.,uTime*.40);
        float pockets=airNoise(vec3(flow*vec2(13.,8.),uTime*.33));
        float beads=stoneNoise(flow*43.);
        float foam=.70*pockets+.30*beads;
        if(foam<.33+.25*uv.y) discard;
        tex=mix(vec3(.46,.53,.49),vec3(.91,.93,.86),smoothstep(.38,.65,foam));
        rough=.42;
    } else if(uVault>.5 && kind==17) {
        vec3 rockColor=triplanar(wPos*.38,N);
        float value=dot(rockColor,vec3(.21,.72,.07));
        float fault=airNoise(wPos*vec3(1.1,.7,1.6));
        float crystal=airNoise(wPos*19.);
        vec3 host=mix(rockColor,vec3(value)*vec3(.89,.94,.95),.62);
        vec3 seam=mix(vec3(.49,.48,.43),vec3(.81,.79,.69),crystal);
        tex=mix(host,seam,smoothstep(.28,.68,fault+.33*(crystal-.5)));
        N=reliefNormal(N,.012*(value+.34*crystal));
        rough=.74;
    } else if(kind>=25 && kind<=29) {
        float grain=stoneNoise(plantRest.xy*180.+plantRest.z*59.);
        if(kind==26) {
            if(dot(N,V)<0.) N=-N;
            float panel=fract(uv.x*5.);
            float rib=1.-smoothstep(.012,.062,abs(fract(uv.x*5.+.5)-.5));
            float filament=uv.y*25.+1.7*panel+.43*sin(panel*7.+uv.y*19.);
            float thread=vaultVein(filament,.04)*smoothstep(.04,.21,panel);
            float thin=smoothstep(.16,.86,uv.y)*(.65+.35*sin(panel*3.14159));
            tex=mix(vec3(.39,.217,.10),vec3(.97,.81,.55),thin*.81+grain*.16);
            tex=mix(tex,vec3(.31,.193,.093),.58*rib+.20*thread);
            rough=.29+.15*rib;
            leafTransmission=(.90-.55*rib)*(1.-.22*thread);
        } else if(kind==25) {
            tex=mix(vec3(.16,.12,.078),vec3(.46,.36,.19),.62*grain+.24*max(N.y,0.));
            rough=.84;
        } else {
            tex=kind==27?vec3(.069,.054,.034):kind==28?vec3(.39,.26,.13):vec3(.24,.16,.094);
            rough=kind==27?.17:.54;
        }
    } else if(kind==0) {
        tex=texture(rock,uv).rgb;
        rough=uMaterialRoughness.x;
        if(uHasNormal>.5) N=bumpNormal(N,texture(rockNormal,uv).xyz*2.-1.);
        if(uHasRough>.5) rough*=texture(rockRough,uv).r;
    } else if(kind==1) {
        vec4 stalk=texture(stem,uv);
        tex=stalk.rgb; rough=uHasLeafScan>.5?stalk.a:uMaterialRoughness.y;
    } else if(kind==55) {
        // Crown blades use the photographed lamina and a thinner wine-red
        // lower epidermis. The same central vein interrupts transmitted light.
        vec4 surface=uHasCrownScan>.5?texture(woodOrLeafPack,vec3(uv,3.)):vec4(.29,.38,.16,.48);
        float value=dot(surface.rgb,vec3(.25,.60,.15));
        vec3 lamina=mix(vec3(.075,.115,.081),vec3(.41,.435,.255),value);
        vec3 copper=vec3(.13,.082,.083)+value*vec3(.27,.19,.145);
        tex=upper?mix(lamina,surface.rgb*.46,.19):copper;
        rough=clamp(surface.a*(upper?.78:1.04),.23,.9);
        if(uHasCrownScan>.5) {
            vec2 xy=texture(woodOrLeafPack,vec3(uv,4.)).ag*2.-1.;
            N=registeredNormal(N,normalize(vec3(xy*.78,sqrt(max(.001,1.-dot(xy,xy))))));
            float scatter=dot(texture(woodOrLeafPack,vec3(uv,5.)).rgb,vec3(.3,.55,.15));
            leafTransmission=clamp(.10+.88*scatter,.12,.72);
        }
    } else if(kind==57) {
        vec3 sweep=vec3(.055,.067,.071);
        float shade=(1.-shadow(N))*exp(-dot(wPos.xz,wPos.xz)/950.);
        outColor=vec4(sweep*(1.-.72*shade),1.);
        return;
    } else if(scannedLeaf) {
        bool underside=kind==53;
        if(uHasLeafScan>.5) {
            vec4 surface=texture(woodOrLeafPack,vec3(uv,0.));
            tex=surface.rgb;
            rough=surface.a;
            if(kind!=54) {
                vec3 relief=packedScanNormal(woodOrLeafPack,uv);
                N=registeredNormal(N,normalize(mix(vec3(0.,0.,1.),relief,.73)));
            }
            transmittedColor=pow(texture(woodOrLeafPack,vec3(uv,2.)).rgb,vec3(2.2))*.32;
        } else {
            tex=texture(blade,uv).rgb;
            rough=.49;
            transmittedColor=pow(tex,vec3(2.2))*.45;
        }
        if(underside) {
            vec3 pigment=pow(tex,vec3(2.2));
            tex=pow(pigment+(1.-pigment)*vec3(.014,.026,.028),vec3(1./2.2));
            rough+=.15;
        }
        rough*=uRoughness*uMaterialRoughness.z/.356;
    } else if(kind==2) {
        tex=texture(blade,uv).rgb; rough=uMaterialRoughness.z*uRoughness;
    } else if(kind==5) {
        float across=fract(uv.x), along=uv.y;
        if(uv.x>=13.5) {
            float fiber=stoneNoise(plantRest.xz*vec2(39.,54.));
            tex=mix(vec3(.278,.230,.139),vec3(.536,.467,.299),fiber);
            rough=.86;leafTransmission=.08;
            applyLeafScan(0,vec2(across,reliefWeight),.65,N,tex,rough,leafTransmission);
        } else if(uv.x<3.5) {
            float dry=step(1.5,uv.x);
            float weather=stoneNoise(plantRest.xz*.54+vec2(2.,9.));
            float bleaching=smoothstep(.39,.98,along+.26*(weather-.5));
            vec3 fresh=mix(vec3(.158,.224,.084),vec3(.47,.51,.241),along);
            vec3 straw=mix(vec3(.323,.267,.139),vec3(.73,.59,.338),along);
            float wear=.68*dry+.45*weather+.29*bleaching;
            if(uVault>.5) {
                fresh=mix(vec3(.105,.189,.095),vec3(.34,.46,.218),along);
                wear=.73*dry+.18*weather+.15*bleaching;
            }
            tex=mix(fresh,straw,clamp(wear,0.,1.));
            float keel=(1.-smoothstep(.012,.066+fwidth(across),abs(across-.5)))*
                       (1.-smoothstep(.10,.28,fwidth(across)));
            tex*=1.-.13*keel;
            rough=mix(.43,.77,.64*dry+.31*bleaching)+.09*keel;
            leafTransmission=(.70-.32*dry)*(1.-.58*keel);
            applyLeafScan(0,vec2(across,along),.8,N,tex,rough,leafTransmission);
        } else if(uv.x<5.5) {
            tex=mix(vec3(.245,.284,.116),vec3(.59,.51,.275),along);
            rough=.63;leafTransmission=.16;
        } else {
            bool scale=uv.x>9.5;
            bool staminate=scale ? uv.x<11.5 : uv.x<7.5;
            float alongSpike=clamp(reliefWeight,0.,1.);
            vec2 position=vec2(across*4.,alongSpike*8.);
            position.x+=.5*mod(floor(position.y),2.);
            vec2 local=fract(position)-.5;
            float glume=1.-smoothstep(.20,.53,abs(local.x)+.58*abs(local.y+.06));
            float fleck=stoneNoise(plantRest.xz*151.+plantRest.y*113.);
            vec3 husk=staminate?vec3(.48,.353,.159):vec3(.32,.224,.108);
            tex=husk*(.68+.43*fleck+.16*glume);
            if(scale) {
                float seam=(1.-smoothstep(.03,.17+fwidth(across),abs(across-.5)))*.12;
                float papery=smoothstep(.59,.99,alongSpike+.16*(fleck-.5));
                tex=mix(husk*(.92+.32*fleck+seam),
                        staminate?vec3(.72,.579,.287):vec3(.59,.442,.237),papery);
            }
            rough=.78-.11*fleck;leafTransmission=scale?.19:.09;
        }
    } else if(kind==31 || kind==32) {
        vaultTornWood(kind,uv,reliefWeight,N,tex,rough);
    } else if(kind==6 || kind==30 || kind==78) {
        vec4 original=texture(bark,vec3(uv,0.));
        tex=uHasBark>.5 ? original.rgb : texture(rock,uv*vec2(1.,.21)).rgb;
        float dryRoughness=uHasBarkRoughness>.5?original.a:.88;
        vec3 detail=uHasBarkNormal>.5?texture(bark,vec3(uv,1.)).rgb*2.-1.:vec3(0.,0.,1.);
        if(kind==30 && uFissured>.5) {
            vec2 st=vaultReliefUV(buttressBark,uv*vec2(1.95,1.04),N,.085*reliefWeight);
            vec4 willow=texture(buttressBark,vec3(st,0.));
            // Bark at the creek retains an umber stain between silver ridges.
            vec3 patina=mix(vec3(.66,.58,.48),vec3(.74,.68,.58),
                            smoothstep(.20,.68,dot(willow.rgb,vec3(.21,.72,.07))));
            tex=mix(tex,willow.rgb*patina,reliefWeight);
            dryRoughness=mix(dryRoughness,willow.a,reliefWeight);
            detail=mix(detail,packedScanNormal(buttressBark,st),reliefWeight);
        }
        float exposure=stoneNoise(plantRest.xz*.64+plantRest.y*.23);
        float damp=smoothstep(.31,.74,exposure);
        float value=dot(tex,vec3(.21,.72,.07));
        tex=mix(tex,vec3(value)*vec3(.99,1.,.93),.19)*mix(1.04,.82,damp);
        rough=clamp(dryRoughness*(1.-.39*damp),.40,.97);
        if(uHasBarkNormal>.5 || (kind==30 && uFissured>.5))
            N=registeredNormal(N,normalize(detail));
        if(uVault>.5 && uHasVaultMoss>.5 && wPos.y<6.) {
            vec3 woodNormal=normalize(wNormal);
            // Damp grooves on the root retain growth above the scoured waterline.
            float grooves=1.-smoothstep(.18,.49,value);
            float ledge=clamp(woodNormal.y,0.,1.);
            float island=airNoise(plantRest*vec3(1.8,.67,1.8))*.75
                        +.25*airNoise(plantRest*11.);
            float cover=smoothstep(.64,.84,island+.25*ledge+.19*grooves)
                       *smoothstep(seaHeight-.08,seaHeight+.37,wPos.y)
                       *(1.-smoothstep(1.,5.5,wPos.y));
            if(kind==30) {
                float growth=smoothstep(.67,.87,island+.30*ledge+.13*grooves)
                             *smoothstep(seaHeight+.12,seaHeight+.81,wPos.y);
                cover=mix(cover,growth,reliefWeight);
            }
            vec3 live=vaultCover(stem,plantRest/.65,woodNormal);
            vec3 moss=vaultMossPigment(live,island);
            tex=mix(tex,moss,cover);
            N=normalize(mix(N,vaultMossRelief(plantRest/.65,woodNormal),cover));
            rough=mix(rough,.89,cover);
            float soak=1.-smoothstep(seaHeight,seaHeight+.65,wPos.y+.21*(island-.5));
            tex*=1.-.30*soak;
            rough=mix(rough,.29,soak);
        }
        if(kind==30) {
            // A seep follows one cambium furrow uphill from the splash zone.
            float track=uv.x-1.74+.080*sin(uv.y*2.4)+.041*sin(uv.y*6.2);
            float wet=(1.-smoothstep(.035,.095,abs(track)))*
                      (1.-smoothstep(.5,2.8,wPos.y))*reliefWeight;
            tex*=1.-.35*wet;
            rough=mix(rough,.22,wet);
            N=normalize(mix(N,normalize(wNormal),.62*wet));
        }
    } else if(kind==7) {
        float vein=cloudNoise(wPos*vec3(8.,.44,8.));
        tex=mix(vec3(.17,.17,.145),vec3(.29,.28,.235),vein);
        rough=.68;
    } else if(kind==8 || kind==59) {
        bool senescent=kind==59 && uv.x>=2.;
        vec2 chart=uv-vec2(senescent?2.:0.,0.);
        float t=chart.y, side=abs(chart.x-.5);
        float patch=airNoise(plantRest*1.42);
        float freeTip=smoothstep(.73,.98,t);
        float age=airNoise(plantRest*.32+vec3(2.1,.8,7.));
        bool woody=kind==8;
        float veins=(t-.56*side+.094*side*side)*(woody?9.:6.);
        float fw=fwidth(veins);
        float laterals=(1.-smoothstep(.012,.065+fw,abs(fract(veins+.5)-.5)))*
                       (1.-smoothstep(.12,.44,fw))*(1.-smoothstep(.30,.48,side));
        float midrib=veinLine(side,mix(.027,.004,t),fwidth(uv.x));
        tex=woody?mix(vec3(.145,.238,.153),vec3(.368,.448,.213),patch):
                  mix(vec3(.144,.265,.183),vec3(.306,.429,.229),patch);
        float exposed=freeTip*smoothstep(.49,.78,age)+smoothstep(.38,.50,side)*
                      smoothstep(.52,.81,patch)*smoothstep(.48,.69,age);
        tex=mix(tex,vec3(.428,.350,.185),clamp(exposed*.64,0.,1.));
        if(!upper) tex=mix(tex,vec3(.397,.469,.304),.29);
        tex+=vec3(.084,.084,.042)*midrib+vec3(.055,.052,.019)*laterals;
        rough=upper?mix(.32,.50,age):.66;
        leafTransmission=(woody?.61:.78)*(1.-.59*midrib)*(1.-.29*laterals)*(1.-.35*exposed);
        if(senescent) {
            tex=mix(vec3(.264,.187,.093),vec3(.506,.393,.210),patch);
            rough=.79;
            leafTransmission*=.31;
        }
        applyLeafScan(woody?2:1,chart,.86,N,tex,rough,leafTransmission);
    } else if(kind==60 || kind==62) {
        float fibers=.5+.5*cos(uv.x*56.55+.48*sin(uv.y*11.));
        float weather=airNoise(plantRest*6.7);
        if(kind==62)
            tex=mix(vec3(.236,.137,.070),vec3(.559,.352,.143),.68*weather+.32*fibers);
        else
            tex=mix(vec3(.188,.243,.119),vec3(.485,.565,.252),.48*weather+.27*fibers+.25*uv.y);
        rough=kind==62?.78:.48;
    } else if(pinna || kind==61) {
        shadePinna(upper,N,tex,rough,leafTransmission);
    } else if(kind==14) {
        if(uVault>.5) {
            vaultBankFloor(wPos,normalize(wNormal),tex,N,rough);
        } else {
            float damp=stoneNoise(wPos.xz*.83);
            tex=uHasDuff>.5?forestLitter(wPos.xz):texture(rock,wPos.xz*.73).rgb*vec3(.54,.42,.26);
            tex*=mix(.72,.99,damp);
            rough=mix(.56,.92,damp);
        }
    } else if(kind==10) {
        float u=fract(uv.x), v=uv.y, age=clamp(reliefWeight,0.,1.);
        bool interior=uv.x>1.5 && uv.x<3.5, hood=uv.x>3.5 && uv.x<5.5;
        bool wing=uv.x>5.5 && uv.x<7.5, basal=uv.x>7.5;
        float longitude=u*6.2831853;
        float tissue=stoneNoise(plantRest.xz*25.+plantRest.y*9.);
        float stain=stoneNoise(plantRest.xz*8.3+plantRest.y*4.7);
        // Ascending veins flare and bifurcate as the tube widens. A network
        // of smaller walls bounds the translucent windows below the lip.
        float channel=11.*u+.27*sin(v*6.+2.*longitude+8.*age)+.13*sin(5.*longitude-v*3.);
        float fork=channel*2.+.62*sin(v*7.+longitude)+.22*sin(4.*longitude+6.*v);
        if(hood || basal) {
            float side=u-.5;
            channel=(side*side*sign(side)*16.-v*2.9)+.16*sin(v*8.+u*5.);
            fork=channel*2.2+.72*abs(side)+.24*sin(v*9.);
        }
        float rib=veinLine(fract(channel+.5)-.5,.041,fwidth(channel))*
                  (1.-smoothstep(.055,.38,fwidth(channel)));
        float branch=veinLine(fract(fork+.5)-.5,.039,fwidth(fork))*
                     (1.-smoothstep(.07,.38,fwidth(fork)));
        if(hood || basal) rib=max(rib,1.-smoothstep(.009,.032+fwidth(u),abs(u-.5)));
        vec2 cell=vec2(u*37.,v*19.)+vec2(.55*sin(2.*longitude+v*8.),4.*age+.41*sin(5.*longitude));
        cell+=vec2(.45,.24)*(tissue-.5)+vec2(.72,-.66)*(stain-.5);
        float nearest=8.,next=8.;
        vec2 local=fract(cell),id=floor(cell);
        for(int j=-1;j<=1;++j)for(int i=-1;i<=1;++i) {
            vec2 ij=vec2(i,j),key=vec2(mod(id.x+ij.x,37.),id.y+ij.y);
            vec2 delta=ij+.20+.60*vec2(stoneHash(key),stoneHash(key+19.17))-local;
            float d=dot(delta,delta);
            if(d<nearest) {next=nearest;nearest=d;} else next=min(next,d);
        }
        float footprint=max(fwidth(cell.x),fwidth(cell.y));
        float cellWall=(1.-smoothstep(.013,.089+footprint,next-nearest))*
                       (1.-smoothstep(.18,.65,footprint));
        float vein=max(rib,.77*branch*smoothstep(.16,.65,v));
        float windows=smoothstep(.49,.85,v+.09*(stain-.5))*(1.-vein)*
                      (1.-.91*cellWall)*smoothstep(.18,.79,.60*tissue+.40*stain);
        float lip=hood||wing||basal?0.:smoothstep(.887,.975,v);
        float rush=smoothstep(.32,.87,.68*age+.26*v+.28*stain);
        float freckles=stoneNoise(plantRest.xz*126.+plantRest.y*73.);
        float oxidized=smoothstep(.68,.82,freckles)*smoothstep(.44,.81,stain)*age;
        vec3 olive=mix(vec3(.196,.240,.118),vec3(.427,.421,.197),v);
        vec3 copper=mix(vec3(.305,.137,.102),vec3(.602,.316,.186),v);
        tex=mix(olive,copper,rush)*(.86+.20*tissue+.07*freckles);
        tex=mix(tex,vec3(.69,.675,.438),windows*(hood?.58:.62));
        tex=mix(tex,tex*vec3(.72,.56,.60),clamp(.61*vein+.34*cellWall*smoothstep(.48,.85,v),0.,1.));
        tex=mix(tex,tex*vec3(.63,.48,.44),oxidized*.66);
        float flute=113.*u+.91*sin(longitude*7.)+1.4*sin(longitude*3.+age);
        float comb=(.5+.5*cos(6.2831853*flute))*(1.-smoothstep(.12,.5,fwidth(flute)));
        vec3 lipColor=mix(vec3(.575,.322,.191),vec3(.70,.427,.252),.30+.34*comb+.18*stain);
        tex=mix(tex,mix(tex,lipColor*(.88+.20*stain),.86),lip);
        if(interior) tex*=mix(vec3(.33,.28,.30),vec3(.93,.88,.83),smoothstep(.38,.93,v));
        if(basal || wing) tex=mix(olive,tex,basal?.32:.58)*(.84+.22*v);
        float cuticle=lip*.7+(interior?.18:0.);
        rough=clamp(.50+.12*stain+.12*vein-.39*cuticle,.24,.80);
        float relief=.00017*vein+.00010*cellWall+.00019*lip*comb+.00010*tissue;
        N=reliefNormal(N,relief);
        leafTransmission=(.40+.36*windows+.13*v)*(1.-.42*vein)*(1.-.62*lip);
    } else if(kind==9) {
        vec3 surface=waterInterface(wPos,V);
        outColor=vec4(viewFromWater()?surface:mistOverLand(surface),1.);
        return;
    } else if(uVault>.5 && kind==3) {
        // The shallow bar uses registered color and height from river gravel.
        // The calibrated physical tile sets the size of the smallest grains.
        if(uHasMeadow>.5) {
            creekGravel(wPos,normalize(wNormal),tex,N,rough);
        } else {
            float grit=dot(stonePatch(wPos.xz*(3.9/2.16)),vec3(.21,.72,.07));
            tex=vec3(.29,.26,.20)*(.59+.89*grit);
            rough=.68;
        }
    } else if(kind==3 && wPos.y<seaHeight) {
        float pebble=stoneNoise(wPos.xz*9.1), beds=stoneNoise(wPos.xz*.23);
        float ridges=.5+.5*cos(dot(wPos.xz,vec2(11.8,6.4)) + 3.2*beds);
        vec3 sand=mix(vec3(.289,.254,.182),vec3(.556,.489,.362),.21+.39*pebble+.22*beds+.16*ridges);
        float seams=smoothstep(.46,.79,beds+.10*pebble);
        tex=mix(sand,triplanar(wPos*.90,N)*vec3(.87,.93,.89),.65*seams);
        N=reliefNormal(N,.0028*ridges+.0018*pebble);
        rough=.77;
    } else {
        tex=triplanar(wPos*.38,N);
        float value=dot(tex,vec3(.21,.72,.07));
        float patch=windExposure();
        if(kind==11) {
            float wet=1.-smoothstep(-2.7,-.9,wPos.y);
            tex=mix(tex,vec3(value)*vec3(.89,.94,.95),.62)*mix(.94,.58,wet);
            rough=mix(.81,.35,wet);
        } else if(kind==4) {
            // Fractures cut through the faces; snow catches on horizontal ledges
            // and on the sheltered side of an arête before reaching the summit.
            vec2 foldUV=vec2(wPos.x*.021+wPos.y*.009+wPos.z*.006,
                             wPos.y*.028+wPos.x*.008-wPos.z*.016);
            float slab=dot(stonePatch(foldUV),vec3(.21,.72,.07));
            float fracture=smoothstep(.28,.57,slab);
            float layers=stoneNoise(vec2(wPos.x*.026+wPos.z*.012,wPos.y*.36));
            tex=vec3(.17+.29*fracture)*mix(vec3(.74,.77,.79),vec3(1.03,.99,.88),layers);
            vec3 raised=wPos+wNormal*(slab-.43)*1.9;
            vec3 detailNormal=normalize(cross(dFdx(raised),dFdy(raised)));
            if(dot(detailNormal,N)<0.) detailNormal=-detailNormal;
            N=normalize(mix(N,detailNormal,.50));
            float pocket=cloudNoise(wPos*vec3(.052,.083,.048)+vec3(6.,2.,11.));
            float elevation=wPos.y+19.*N.z+42.*(pocket-.57);
            float bed=N.y+.59*(fracture-.57)+.70*(pocket-.54);
            float snow=smoothstep(34.,72.,elevation)*smoothstep(.46,.85,bed);
            float frost=stoneNoise(wPos.xz*.72+wPos.y*.11);
            tex=mix(tex,mix(vec3(.58,.65,.70),vec3(.87,.88,.85),.6*frost+.4*fracture),snow);
            rough=mix(.81,.93,snow);
        } else {
            float slope=smoothstep(.55,.87,N.y);
            float upland=smoothstep(-2.65,-1.75,wPos.y);
            // Match the depression in the terrain and let damp grass thin out
            // irregularly along its margins.
            float swaleCenter=-12.+5.8*sin(.078*wPos.z+1.2)+.050*wPos.z;
            float drainage=abs(wPos.x-swaleCenter)+1.25*(patch-.5);
            float runnel=(1.-smoothstep(.35,3.75,drainage))*slope;
            float cover=slope*upland*mix(.73,.98,patch)*(1.-.81*runnel);
            vec3 soil=mix(vec3(value)*vec3(.87,.85,.72),tex,.30);
            vec3 thatch=mix(vec3(.39,.37,.21),vec3(.54,.465,.29),patch);
            if(uHasMeadow>.5) {
                vec2 tuftUV=wPos.xz*.74;
                vec2 turned=mat2(.73,-.68,.68,.73)*tuftUV*.86+vec2(5.1,2.6);
                vec3 grass=mix(texture(meadow,tuftUV).rgb,texture(meadow,turned).rgb,smoothstep(.28,.70,patch));
                thatch=grass*mix(vec3(.91,.94,.78),vec3(1.06,1.015,.87),patch);
            }
            float wet=max(runnel*.85,1.-smoothstep(-2.3,-1.65,wPos.y));
            soil=mix(soil,soil*vec3(.54,.61,.61),wet);
            tex=mix(soil,thatch,cover);
            float wooded=smoothstep(7.,21.,wPos.x)*(1.-smoothstep(53.,83.,-wPos.z));
            vec3 litter=uHasDuff>.5?forestLitter(wPos.xz):mix(soil*.66,thatch*vec3(.46,.53,.35),.34+.20*patch);
            tex=mix(tex,litter,wooded);
            rough=mix(.94,.54,wet*(1.-.50*cover));
        }
    }
    // Gravel continues across the shoreline mesh edge into damp leaf litter.
    if(uVault>.5 && kind==14 && uHasMeadow>.5 && wPos.y<seaHeight+.34) {
        vec3 gravel,gravelNormal;
        float gravelRough;
        creekGravel(wPos,normalize(wNormal),gravel,gravelNormal,gravelRough);
        float margin=.09*stoneNoise(wPos.xz*8.)+.032*stoneNoise(wPos.xz*31.);
        float cover=1.-smoothstep(.025,.20,wPos.y-seaHeight-margin);
        tex=mix(tex,gravel,cover);
        N=normalize(mix(N,gravelNormal,cover));
        rough=mix(rough,gravelRough,cover);
    }
    vec3 albedo=pow(max(tex,vec3(.001)),vec3(2.2));
    if(uVault>.5) {
        bool bankSolid=kind==3 || kind==6 || kind==14 || kind==17 || kind==24 || kind==48 ||
                       kind==30 || kind==31 || kind==32;
        if(bankSolid && wPos.y<seaHeight+1.4 && creekContains(creekUV(wPos.xz))) {
            vec4 stage=creekState(creekUV(wPos.xz));
            float grit=stoneNoise(wPos.xz*3.1);
            float above=wPos.y-stage.r;
            float film=smoothstep(-.20,-.02,above)*(1.-smoothstep(.06,.71,above+.14*(grit-.5)));
            albedo*=mix(1.,mix(.38,.55,grit),film);
            rough=mix(rough,mix(.06,.14,grit),film);
        }
        vec3 shaded=vaultShade(wPos,N,V,albedo,rough,leafTransmission);
        outColor=vec4(shaded,contactShare);return;
    }
    bool flooded=wPos.y<seaHeight;
    vec3 incomingSun=flooded?-refract(-uSun,vec3(0.,1.,0.),1./waterIndex):uSun;
    float NoL=max(dot(N,incomingSun),0.),NoV=max(dot(N,V),.001);
    vec3 H=normalize(V+incomingSun);
    if(flooded) rough=max(.61,rough);
    float NoH=max(.0001,dot(N,H)),VoH=max(.001,dot(V,H));
    rough=clamp(rough,.12,.98);
    float a2=pow(rough,4.),k=pow(rough+1.,2.)/8.;
    float D=a2/(3.1416*pow(NoH*NoH*(a2-1.)+1.,2.));
    float visibility=.25/((NoV*(1.-k)+k)*(NoL*(1.-k)+k));
    // Water/mineral index contrast is much smaller than air/mineral contrast.
    float f0=flooded?.0036:.034;
    vec3 F=vec3(f0)+(1.-f0)*pow(1.-VoH,5.);
    float sh=shadow(N)*cloudShade(wPos);
    vec4 openSky=localSkylight(wPos);
    float facingSky=directionalSkyResponse(N,openSky.xyz);
    float skyAccess=clamp(.05+.90*facingSky,.15,.99);
    vec3 skyLight=vec3(.33,.41,.48)*openSky.w;
    // Broad diffuse fill from the floor and nearby leaf surfaces persists in deep cover.
    vec3 groundFill=mix(vec3(.047,.064,.049),vec3(.105,.089,.065),openSky.w);
    vec3 lit=albedo*(skyLight*skyAccess+groundFill*(1.-skyAccess*openSky.w));
    vec3 sunlight=vec3(1.72,1.40,1.06);
    lit+=(albedo+F*min(D*visibility,8.))*sunlight*NoL*sh;
    if(kind==70 || kind==74) {
        // Subtle warm hemisphere bounce on shadow side without washing out sunlit highlights
        float shadowWrap=clamp((dot(N,incomingSun)+.45)/1.45,0.,1.)*(1.-NoL);
        lit+=albedo*sunlight*(shadowWrap*.08)*mix(.35,1.,sh);
    }
    if(kind==6||kind==73||pinna||kind==8||kind==10||kind==59||kind==61||scannedLeaf) {
        // Even in overcast light the waxy face or wet eye picks up a soft moving sky reflection.
        vec3 reflected=reflect(-V,N);
        float grazing=(kind==73?.06:.025)+(kind==73?.65:.42)*pow(1.-NoV,5.);
        vec3 environment=uHasSky>.5?pow(photoSky(reflected,2.+rough*6.),vec3(2.2)):skyLight;
        lit+=environment*grazing*(1.-rough*.70)*clamp(dot(skyLight,vec3(.42,1.12,.46)),.06,.85);
    }
    if(kind==72) {
        float wingBack=max(0.,dot(-N,uSun));
        float wingTrans=pow(max(0.,dot(-uSun,V)),3.);
        lit+=albedo*transmittedColor*leafTransmission*(.35+.75*wingBack+1.10*wingTrans)*mix(.35,1.,sh);
    }
    if(kind==71 || kind==74) {
        float thinTrans=pow(max(0.,dot(-uSun,V)),2.4);
        float thinBack=max(0.,dot(-N,uSun));
        lit+=albedo*transmittedColor*leafTransmission*(.24+.50*thinBack+.95*thinTrans)*mix(.30,1.,sh);
    }
    if (coastTissue || scannedLeaf) {
        if(coastTissue) {
            vec3 tint=(kind==5||kind==10)?vec3(1.08,1.,.80):vec3(.95,1.03,.67);
            transmittedColor=albedo*tint*leafTransmission;
        }
        float backlight=max(dot(-N,uSun),0.);
        lit+=transmittedColor*
             (sunlight*backlight*sh+skyLight*.29*max(0.,-N.y));
    } else if (leaf) {
        float trans=pow(max(0.,dot(-uSun,V)),2.);
        float strength=kind==8?.27:(kind==5?.49:.78);
        lit+=albedo*strength*(.24+trans)*(.5+.5*abs(dot(N,uSun)))*sunlight*mix(.20,1.,sh);
    }
    if(wPos.y<seaHeight) {
        lit=submergedLight(lit,wPos,N);
        // The far-side transmission texture stores the bottom at the object.
        // The water interface will attenuate its refracted path exactly once.
        if(uWaterPass<1.5) {
            float path=submergedPath(wPos);
            lit=throughWater(lit,path,-V,.5*(waterDepth(uEye)+waterDepth(wPos)),wPos+V*path);
        }
        outColor=vec4(display(lit),1.);
    } else {
        outColor=vec4(mistOverLand(display(lit)),1.);
    }
})GLSL";
inline const char* sceneFrag=sceneSource.c_str();
const char* skyVert=R"GLSL(#version 330 core
out vec2 screen;
void main(){screen=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2))*2.-1.;gl_Position=vec4(screen,1,1);}
)GLSL";
inline const std::string skySource = std::string("#version 330 core\n") + weatherField + waterMedium + canopy_light::shader + "\nuniform sampler2D shadowMap;\n" + vaultAtmosphere + R"GLSL(
in vec2 screen;
out vec4 outColor;
uniform vec3 uForward,uRight,uUp;
uniform float uAspect,uTan;
void main(){
    vec3 ray=normalize(uForward+uTan*(uRight*screen.x*uAspect+uUp*screen.y));
    outColor=vec4(uVault>.5?vaultSky(ray):(targetContainsWater()?wetSky(ray):stormSky(ray)),1.);
}
)GLSL";
inline const char* skyFrag=skySource.c_str();
inline constexpr char bloomFrag[] = R"GLSL(#version 330 core
in vec2 screen;
out vec4 outColor;
uniform sampler2D sourceColor;
uniform int passKind;
// Extract highlights before averaging. A moving water glint can occupy
// only one of the source samples.
vec3 bloomTap(vec2 uv) {
  vec3 c=texture(sourceColor,uv).rgb;
  if(passKind!=0) return c;
  float y=dot(c,vec3(.2126,.7152,.0722));
  return c*smoothstep(.19,.86,y);
}
void main() {
  vec2 uv=screen*.5+.5;
  vec2 px=1./vec2(textureSize(sourceColor,0));
  if(passKind<2) {
    vec2 d=.59*px;
    outColor=vec4(.25*(bloomTap(uv-d)+bloomTap(uv+d)+
                       bloomTap(uv+vec2(d.x,-d.y))+bloomTap(uv+vec2(-d.x,d.y))),1.);
  } else {
    // Normalized tent. The framebuffer blends this wider halo with the
    // narrow one already stored in the destination level.
    vec3 sum=vec3(0.);
    for(int j=-1;j<=1;++j) for(int i=-1;i<=1;++i)
      sum+=texture(sourceColor,uv+.82*vec2(i,j)*px).rgb*float((2-abs(i))*(2-abs(j)));
    outColor=vec4(sum/16.,.78);
  }
})GLSL";
const char* lensFrag=R"GLSL(#version 330 core
in vec2 screen;out vec4 outColor;
uniform sampler2D sceneColor,sceneDepth,bloomMap;
uniform float uBloom,uCreekGrade;
uniform float focus,uVault,uExposureEV,uContactTan;
uniform float uFlightLens;
float distanceAt(vec2 uv){
  float z=texture(sceneDepth,uv).r;
  return .08*2000./max(.08,2000.-z*(2000.-.08));
}
// Resolve sub-metre contact missed by the 1.25 m light probes. Reconstruct
// the local tangent plane from the closer depth neighbour at silhouettes.
vec3 viewPosition(vec2 uv,vec2 lensScale) {
  float depth=distanceAt(uv);
  return vec3((2.*uv-1.)*lensScale,-1.)*depth;
}
float contactOcclusion(vec2 uv,vec2 px,float z) {
  vec2 lensScale=uContactTan*vec2(px.y/px.x,1.);
  vec3 p=vec3((2.*uv-1.)*lensScale,-1.)*z;
  vec3 l=p-viewPosition(uv-vec2(px.x,0.),lensScale);
  vec3 r=viewPosition(uv+vec2(px.x,0.),lensScale)-p;
  vec3 b=p-viewPosition(uv-vec2(0.,px.y),lensScale);
  vec3 t=viewPosition(uv+vec2(0.,px.y),lensScale)-p;
  vec3 normal=cross(abs(l.z)<abs(r.z)?l:r,abs(b.z)<abs(t.z)?b:t);
  normal/=max(.0000001,length(normal));
  const float radius=.62;
  vec2 extent=radius/(2.*z*lensScale);
  float sum=0.;
  for(int i=0;i<8;i++) {
    float a=(float(i)+.29)*.78539816;
    vec2 dir=vec2(cos(a),sin(a))*extent;
    float horizon=0.;
    for(int j=1;j<=3;j++) {
      float stride=float(j*j)/9.;
      vec2 sampleUV=uv+dir*stride;
      if(any(lessThan(sampleUV,vec2(0.))) || any(greaterThan(sampleUV,vec2(1.))))continue;
      vec3 v=viewPosition(sampleUV,lensScale)-p;
      float d=length(v);
      float elevation=max(0.,dot(v,normal)/max(.0001,d)-.085);
      horizon=max(horizon,elevation*(1.-smoothstep(.15*radius,radius,d)));
    }
    sum+=horizon;
  }
  return sum*.125;
}
void main(){
  vec2 uv=screen*.5+.5;
  vec2 px=1./vec2(textureSize(sceneColor,0));
  float z=distanceAt(uv);
  float blur=clamp(abs(1./focus-1./z)*(uFlightLens>.5?.0012:(uVault>.5?.0033:.013)),0.,.005);
  vec4 scene=texture(sceneColor,uv);
  vec3 color=scene.rgb;
  if(uContactTan>0. && z<38. && scene.a>.005)
    color*=1.-.88*scene.a*contactOcclusion(uv,px,z);
  if(blur>px.y*.38){
    float weight=1.;
    for(int i=1;i<=18;i++){
      float a=float(i)*2.399963;
      vec2 offset=vec2(cos(a)*px.x/px.y,sin(a))*blur*sqrt(float(i)/18.);
      float other=distanceAt(uv+offset);
      // A sharp foreground blade occludes the unfocused mountains behind it.
      float w=smoothstep(.45,.95,other/min(z,focus));
      color+=texture(sceneColor,uv+offset).rgb*w;weight+=w;
    }
    color/=weight;
  }
  if(uBloom>.5) {
    vec3 halo=texture(bloomMap,uv).rgb;
    color+=.40*halo;
  }
  float falloff=1.-.095*dot(screen*.78,screen*.78);
  color*=falloff;
  if(uVault>.5) {
    vec3 x=max(vec3(0.),color*exp2(uExposureEV));
    if(uCreekGrade>.5) {
      const vec3 luma=vec3(.2126,.7152,.0722);
      float y=dot(x,luma);
      // Work in stops so that reflected sky and its dimmer image in the
      // creek travel continuously through the same grade.
      float stops=log2(max(y,.0001)/.18);
      float shade=1.-smoothstep(-3.,.25,stops);
      float sun=smoothstep(-1.,1.8,stops);
      vec3 balance=mix(vec3(1.),vec3(.72,1.01,1.24),shade)*
                   mix(vec3(1.),vec3(1.09,1.025,.91),sun);
      x*=balance*exp2(.17+.12*clamp(stops,-3.,2.));
      float value=dot(x,luma);
      // Ease saturated sunlit tissue toward the shoulder before a single
      // channel clips. This preserves the fine veins in the amber wings.
      float peak=max(x.r,max(x.g,x.b));
      float chroma=mix(1.10,.79,smoothstep(.32,1.9,peak));
      x=max(vec3(0.),mix(vec3(value),x,chroma));
    }
    color=pow(clamp((x*(2.51*x+.03))/(x*(2.43*x+.59)+.14),0.,1.),vec3(1./2.2));
  }
  outColor=vec4(color,1.);
})GLSL";
