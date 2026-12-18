#pragma once

namespace root_vault_materials {
// IDs 19..24 use the same rest-space charts as the bank geometry. Albedo is
// returned in display-encoded RGB, transmission is the thin-sheet fraction.
inline constexpr const char *shader = R"GLSL(
#define vaultMoss stem
#define vaultMossNormal blade
uniform float uHasVaultMoss, uLitterLayer;

vec3 vaultCover(sampler2D atlas, vec3 p, vec3 n) {
    vec3 w=pow(abs(n),vec3(3.));
    w/=max(.0001,w.x+w.y+w.z);
    return w.x*texture(atlas,vec2(-p.z*sign(n.x),p.y)).rgb+
           w.y*texture(atlas,vec2(p.x*sign(n.y),-p.z)).rgb+
           w.z*texture(atlas,vec2(p.x*sign(n.z),p.y)).rgb;
}

vec4 creekTile(float tile,vec2 st) {
    const vec2 atlas=vec2(4224.,2112.), scale=2048./atlas;
    vec2 uv=(vec2(32.+2112.*tile,32.)+2048.*fract(st))/atlas;
    return textureGrad(meadow,uv,dFdx(st)*scale,dFdy(st)*scale);
}

void creekGravel(vec3 p,vec3 geom,out vec3 pigment,out vec3 normal,out float roughness) {
    vec4 gravel=creekTile(0.,p.xz/2.16);
    float luma=dot(gravel.rgb,vec3(.21,.72,.07));
    float wet=1.-smoothstep(.01,.21,p.y-seaHeight);
    pigment=mix(gravel.rgb,vec3(luma)*vec3(.96,1.00,.98),.32)*mix(.92,.64,wet);
    normal=reliefNormal(geom,.019*gravel.a);
    roughness=mix(.77,.39,wet);
}

vec4 creekCushion(vec3 p,vec3 n) {
    vec3 w=pow(abs(n),vec3(3.));
    w/=max(.0001,w.x+w.y+w.z);
    return w.x*creekTile(1.,vec2(-p.z*sign(n.x),p.y))+
           w.y*creekTile(1.,vec2(p.x*sign(n.y),-p.z))+
           w.z*creekTile(1.,vec2(p.x*sign(n.z),p.y));
}

vec3 vaultMappedRelief(sampler2D normalMap,vec3 p,vec3 n,float strength) {
    vec3 w=pow(abs(n),vec3(3.));
    w/=max(.0001,w.x+w.y+w.z);
    vec2 x=texture(normalMap,vec2(-p.z*sign(n.x),p.y)).xy*2.-1.;
    vec2 y=texture(normalMap,vec2(p.x*sign(n.y),-p.z)).xy*2.-1.;
    vec2 z=texture(normalMap,vec2(p.x*sign(n.z),p.y)).xy*2.-1.;
    vec3 slope=w.x*vec3(0.,x.y,-x.x*sign(n.x))+
               w.y*vec3(y.x*sign(n.y),0.,-y.y)+
               w.z*vec3(z.x*sign(n.z),z.y,0.);
    return normalize(n+strength*(slope-n*dot(slope,n)));
}

vec3 vaultMossRelief(vec3 p,vec3 n) {
    return vaultMappedRelief(vaultMossNormal,p,n,.65);
}

// Camera-exposed green scan values need a restrained olive tint in this damp ravine.
vec3 vaultMossPigment(vec3 scan,float island) {
    float value=dot(scan,vec3(.21,.72,.07));
    // The wet bases of cushions hold humus. Tips on exposed mounds dry first.
    float tips=smoothstep(.23,.61,value)*smoothstep(.31,.72,island);
    vec3 olive=mix(vec3(.76,.755,.59),vec3(1.0,1.015,.635),tips)*value;
    return mix(olive,scan,.24)*(.64+.25*tips);
}

// The 1.30 m mud scan wraps from the inclined bank onto the vertical cut.
// Interpolate its height and pigment together so grains catch grazing light.
void vaultEarth(vec3 p,vec3 geom,out vec3 pigment,out vec3 normal) {
    vec3 axis=pow(abs(geom),vec3(6.));
    axis/=max(.001,axis.x+axis.y+axis.z);
    vec3 metres=p/1.30;
    float layer=uLitterLayer+2.;
    vec4 soil=axis.x*texture(woodOrLeafPack,vec3(metres.zy,layer))
             +axis.y*texture(woodOrLeafPack,vec3(metres.xz,layer))
             +axis.z*texture(woodOrLeafPack,vec3(metres.xy,layer));
    // Fine organic matter collects in pores and darkens retained water there.
    float pore=1.-smoothstep(.22,.72,soil.a);
    pigment=soil.rgb*mix(vec3(.89,.84,.77),vec3(.61,.57,.51),pore);
    normal=reliefNormal(geom,.027*soil.a);
}

// Registered color, OpenGL normal XY, roughness and height from one patch
// of forest floor. Raised leaves from one chart overlap the other chart
// at its edge, keeping individual blades and stems intact.
void vaultLitter(vec3 p,vec3 geom,out vec3 color,out vec3 normal,out float rough) {
    vec2 a=p.xz/1.26;
    vec2 b=mat2(.82,-.572,.572,.82)*a+vec2(1.7,5.4);
    vec4 formA=texture(woodOrLeafPack,vec3(a,uLitterLayer+1.));
    vec4 formB=texture(woodOrLeafPack,vec3(b,uLitterLayer+1.));
    float patch=stoneNoise(p.xz*.59);
    float overlap=smoothstep(.42,.58,patch+.32*(formB.r-formA.r));
    float height=mix(formA.r,formB.r,overlap);
    float wet=1.-smoothstep(.10,.87,p.y-seaHeight+.23*(patch-.5));
    vec4 leaves=mix(texture(woodOrLeafPack,vec3(a,uLitterLayer)),
                    texture(woodOrLeafPack,vec3(b,uLitterLayer)),overlap);
    vec2 na=formA.ag*2.-1.;
    vec2 nb=formB.ag*2.-1.;
    normal=normalize(mix(registeredNormal(a,geom,vec3(na,sqrt(max(.001,1.-dot(na,na))))),
                         registeredNormal(b,geom,vec3(nb,sqrt(max(.001,1.-dot(nb,nb))))),overlap));
    // Leaf fragments collect on shelves. On steeper banks, only the deepest
    // pockets retain them; exposed mineral soil follows the face in 3D.
    float pocket=stoneNoise(p.xz*2.65+.19*p.y);
    float deposit=smoothstep(.42,.84,geom.y+.34*(height-.5)+.25*(patch-.5)+.19*(pocket-.5));
    vec3 sediment, sedimentNormal;
    vaultEarth(p,geom,sediment,sedimentNormal);
    color=mix(sediment,
              leaves.rgb*mix(vec3(.69,.69,.65),vec3(.89,.84,.75),patch),deposit)*mix(1.,.68,wet);
    normal=normalize(mix(sedimentNormal,normal,deposit));
    rough=mix(mix(.89,clamp(leaves.a,.26,.98),deposit),.43,wet*.80);
}

void vaultBankFloor(vec3 p,vec3 geom,out vec3 tex,out vec3 N,out float rough) {
    N=geom;
    float damp=stoneNoise(p.xz*.83);
    if(uLitterLayer>=0.) {
        vaultLitter(p,geom,tex,N,rough);
    } else {
        tex=uHasDuff>.5?forestLitter(p.xz):texture(rock,p.xz*.73).rgb*vec3(.54,.42,.26);
        tex*=mix(.72,.99,damp);
        rough=mix(.56,.92,damp);
    }
    if(uHasVaultMoss>.5) {
        // Damp shelves hold contiguous colonies between individual moss
        // cushions. Scoured gravel and the steep cut face stay exposed.
        float shelf=smoothstep(.52,.86,geom.y)*smoothstep(.07,.57,p.y-seaHeight);
        float colony=.64*damp+.36*stoneNoise(p.xz*3.6+12.);
        float cover=shelf*smoothstep(.25,.66,colony);
        float humus=dot(tex,vec3(.21,.72,.07));
        tex=mix(tex,humus*vec3(.83,.78,.68),.41);
        vec3 moss=vaultMossPigment(vaultCover(stem,p/.65,geom),colony);
        tex=mix(tex,moss,cover);
        N=normalize(mix(N,vaultMossRelief(p/.65,geom),cover));
        rough=mix(rough,.86,cover);
    }
}

// Intersect a short view ray with the residual height above the displaced
// mesh. Chart derivatives convert metres to UV on the actual curved surface.
// Explicit gradients keep all iterations on the same filtered mip level.
vec2 vaultReliefUV(sampler2DArray atlas,vec2 st,vec3 n,float metres) {
    vec3 ex=dFdx(wPos),ey=dFdy(wPos),v=normalize(uEye-wPos);
    vec2 dx=dFdx(st),dy=dFdy(st);
    vec3 dualX=cross(ey,n),dualY=cross(n,ex);
    float det=dot(ex,dualX);
    if(abs(det)<1.e-12) return st;
    vec2 ray=metres*(dx*dot(v,dualX)+dy*dot(v,dualY))/(det*max(.25,abs(dot(v,n))));
    ray/=max(1.,length(ray)/.065);
    float z=.5,previous=.5;
    for(int j=0;j<=8;++j) {
        vec4 sampleDepth=textureGrad(atlas,vec3(st+ray*z,2.),dx,dy);
        float gap=z-(sampleDepth.a-sampleDepth.r);
        if(gap<=0.) {
            float hit=mix(z,z+.125,clamp(-gap/max(.0001,previous-gap),0.,1.));
            return st+ray*hit;
        }
        previous=gap;
        z-=.125;
    }
    return st-.5*ray;
}

vec3 packedScanNormal(sampler2DArray material,vec2 st) {
    vec2 xy=texture(material,vec3(st,1.)).ag*2.-1.;
    return normalize(vec3(xy,sqrt(max(.0001,1.-dot(xy,xy)))));
}

// Torn cambium carries fibres in the growth chart. A blunter, water-darkened
// surface sits at the back of the wound. The depth lane records local shelter.
void vaultTornWood(int material,vec2 st,float shelter,inout vec3 n,out vec3 color,out float rough) {
    vec2 chart=st*vec2(.87,1.19);
    float strand=stoneNoise(st*vec2(34.,2.7));
    float fleck=stoneNoise(st*vec2(165.,34.));
    float fibre=.36*strand+.14*fleck;
    float rawRough=.72;
    if(uHasWood>.5) {
        chart=vaultReliefUV(woodOrLeafPack,chart,n,.023);
        vec4 scan=texture(woodOrLeafPack,vec3(chart,0.));
        fibre+=1.22*dot(scan.rgb,vec3(.21,.72,.07))-.19;
        rawRough=scan.a;
        n=registeredNormal(n,packedScanNormal(woodOrLeafPack,chart));
    } else {
        fibre+=.46*stoneNoise(st*vec2(5.,1.3));
        n=reliefNormal(n,.008*strand+.002*fleck);
    }
    fibre=clamp(fibre,0.,1.);
    if(material==31) {
        color=mix(vec3(.29,.174,.091),vec3(.73,.544,.32),fibre);
        rough=clamp(rawRough*.93,.49,.86);
    } else {
        color=mix(vec3(.13,.096,.063),vec3(.44,.32,.214),fibre);
        color*=1.-.16*shelter;
        rough=mix(clamp(rawRough,.55,.87),.41,shelter);
    }
}

// Resolve primary rays and branching cross-veins in the pleated umbrella.
// The mesh records rib count in U, so pigment follows the modeled folds.
float vaultVein(float x,float width) {
    float footprint=fwidth(x);
    float d=abs(fract(x+.5)-.5);
    return (1.-smoothstep(width,width+max(.008,footprint*.58),d))*
           (1.-smoothstep(.21,.63,footprint));
}

bool rootVaultBankMaterial(int material,vec3 p,vec2 st,bool upper,
                           inout vec3 n,out vec3 color,out float rough,out float transmission) {
    transmission=0.;
    if(material<19 || material>24) return false;
    float pocket=airNoise(p*2.67+vec3(.2,5.1,1.7));
    if(material==19 && st.x>2.) {
        float leaf=clamp(st.y,0.,1.);
        color=mix(vec3(.156,.201,.081),vec3(.473,.506,.225),leaf)*(.78+.27*pocket);
        if(st.x>3.) color=mix(vec3(.302,.162,.085),vec3(.532,.340,.174),leaf);
        rough=.79-.13*leaf;
        transmission=.25*leaf;
    } else if(material==19) {
        float film=airNoise(p*25.7+vec3(1.,12.,2.));
        vec3 moss=mix(vec3(.18,.215,.077),vec3(.39,.402,.16),pocket*.66+film*.34);
        float terrace=st.x<-.95?1.:0.;
        float edge=clamp(-st.x-1.,0.,1.);
        float island=.46*pocket+.29*airNoise(p*8.4)+.25*film;
        float cover=1.-terrace*smoothstep(.51,.93,edge+(1.-island)*.30);
        cover*=mix(1.,smoothstep(.26,.55,island),terrace);
        vec3 geom=n,soil=vec3(0.),soilNormal=geom;
        float soilRough=.86;
        if(terrace>.5)
            vaultBankFloor(p,geom,soil,soilNormal,soilRough);
        vec3 mossNormal=geom;
        if(uHasVaultMoss>.5) {
            moss=vaultMossPigment(vaultCover(vaultMoss,p/.65,geom),island);
            mossNormal=vaultMossRelief(p/.65,geom);
        }
        n=normalize(mix(soilNormal,mossNormal,cover));
        color=mix(soil,moss,cover);
        rough=mix(soilRough,mix(.70,.93,film),cover);
    } else if(material==20) {
        float v=clamp(st.y,0.,1.);
        float ray=vaultVein(st.x,mix(.074,.015,v));
        float radial=abs(fract(st.x+.5)-.5);
        float veinPath=v*15.-radial*(1.5+2.3*radial)+.50*airNoise(p*3.3);
        float branches=vaultVein(veinPath,.038)*smoothstep(.035,.20,radial)*(1.-.42*v);
        // Adjacent flutes bunch and relax as the tissue grows away from the petiole.
        float tissue=airNoise(p*7.8);
        float fibers=airNoise(p*51.);
        float flutes=st.x*3.+.65*(tissue-.5)+.18*sin(veinPath*.67)+.29*v;
        float cord=vaultVein(flutes,.065)*smoothstep(.12,.66,v);
        float ridge=.5+.5*cos(6.283185*flutes);
        ridge*=1.-smoothstep(.16,.45,fwidth(flutes));
        float crown=smoothstep(.03,.42,v);
        float juvenile=step(28.,st.x)*(1.-step(60.,st.x));
        float mature=step(60.,st.x);
        float worn=(.28+.72*mature)*smoothstep(.69,.98,v)*smoothstep(.48,.79,pocket+.16*(fibers-.5));
        float film=smoothstep(.28,.72,.69*tissue+.31*fibers);
        // Minute beads hold at the pleat bottoms and near the torn margin.
        float beadField=airNoise(p*83.+vec3(13.,9.,1.));
        float bead=smoothstep(.72,.89,beadField)*(1.-smoothstep(.36,.83,length(fwidth(p))*83.));
        // Finer connections loop between the side veins. Their contrast fades with pixel size.
        float bridgePath=radial*14.+.63*sin(veinPath*3.14159)+.30*(tissue-.5);
        float meshVein=vaultVein(bridgePath,.038)*smoothstep(.11,.35,radial)*
                       smoothstep(.17,.45,v)*(1.-smoothstep(.88,1.,v));
        float cellBulge=(1.-meshVein)*(1.-branches)*(1.-ray);
        if(upper) {
            vec3 cuticle=mix(vec3(.104,.143,.119),vec3(.271,.300,.236),.62*pocket+.38*tissue);
            cuticle=mix(cuticle,vec3(.291,.371,.184),juvenile*.50);
            color=mix(cuticle,vec3(.410,.291,.153),worn*.86);
            color+=vec3(.041,.046,.033)*ray+vec3(.030,.030,.018)*branches;
            color+=vec3(.019,.024,.014)*cord+vec3(.026,.032,.012)*meshVein;
            color+=vec3(.048,.064,.022)*cellBulge*smoothstep(.31,.74,tissue);
            color*=.88+.16*fibers+.10*tissue;
            rough=clamp(.43-.15*film+.18*worn+.07*ray-.085*bead,.23,.69);
        } else {
            float thin=.46*pocket+.31*tissue+.23*v;
            color=mix(vec3(.232,.089,.091),vec3(.496,.209,.149),thin);
            color*=1.-.14*ray-.12*branches-.07*meshVein;
            color+=vec3(.089,.049,.019)*ray+vec3(.040,.029,.014)*branches;
            color=mix(color,vec3(.432,.312,.170),worn*.70);
            color+=vec3(.028,.014,.007)*cord;
            rough=.46+.15*tissue+.085*worn;
        }
        float relief=crown*((upper?-.0031:.0058)*ray+(upper?-.00090:.0017)*branches)
                     + (upper?.009:-.0068)*ridge*crown+.0011*cord+.00036*fibers+.00073*bead;
        n=reliefNormal(n,relief+.0016*cellBulge*crown);
        transmission=(upper?.48:.74)*(1.+.16*juvenile)*(1.-.84*ray)*
                     (1.-.48*branches)*(1.-.19*meshVein)*(1.-.52*worn);
        // Each pleat has a radial midrib; blend the broadleaf scan into that
        // sector only where its mesh and texture chart are well resolved.
        vec2 chart=vec2(fract(st.x+.5),v);
        float scanWeight=.43*crown*(1.-smoothstep(.35,.49,radial));
        applyLeafScan(2,chart,scanWeight,n,color,rough,transmission);
    } else if(material==21) {
        float bundle=st.x*6.+.15*sin(st.y*8.7);
        float rib=vaultVein(bundle,.092);
        float fibre=vaultVein(st.x*24.+.17*sin(st.y*19.),.057);
        float sheath=smoothstep(.62,.85,pocket+.14*cos(6.283*bundle));
        color=mix(vec3(.154,.194,.118),vec3(.341,.264,.145),pocket);
        color=mix(color,vec3(.330,.169,.135),.62*sheath);
        color*=.84+.10*rib+.08*fibre+.10*clamp(st.y,0.,1.);
        n=reliefNormal(n,.00054*rib+.00012*fibre);
        rough=.48+.16*pocket+.09*sheath;
    } else if(material==22) {
        float x=fract(st.x), v=clamp(st.y,0.,1.);
        float tissue=.65*airNoise(p*39.)+.35*airNoise(p*108.);
        if(st.x>23.) {
            float pollen=smoothstep(.54,.64,x);
            color=mix(vec3(.74,.605,.315),vec3(.83,.438,.107),pollen)*(.83+.30*tissue);
            rough=.44+.35*pollen;
            transmission=.32*(1.-pollen);
        } else {
            float mid=1.-smoothstep(.013,.052+fwidth(x),abs(x-.5));
            float flank=abs(2.*x-1.);
            float threads=vaultVein(3.7*x+.6*flank*v+.15*sin(v*6.),.051);
            float capillary=vaultVein(v*10.-flank*2.7+.13*sin(x*12.),.040)*smoothstep(.12,.63,flank);
            float inner=step(7.,st.x)*(1.-step(15.,st.x)), bud=step(15.,st.x);
            vec3 calyx=mix(vec3(.245,.314,.151),vec3(.455,.463,.216),pocket);
            vec3 gold=mix(vec3(.743,.402,.136),vec3(.944,.751,.400),tissue);
            gold=mix(gold,vec3(.829,.390,.190),inner*.52);
            float blush=smoothstep(.43,.72,v)*smoothstep(.31,.72,flank+.2*(tissue-.5));
            color=mix(calyx,gold,smoothstep(.08,.74,v)*(1.-.51*bud));
            color=mix(color,vec3(.595,.231,.142),blush*(.26+.23*inner));
            color+=vec3(.076,.074,.039)*(mid+.57*threads+.32*capillary);
            rough=.40+.18*tissue+.09*bud;
            n=reliefNormal(n,.0014*mid+.00067*threads+.00032*capillary+.00026*tissue);
            transmission=(.40+.39*v)*(1.-.56*mid)*(1.-.23*threads)*(1.-.39*bud);
            applyLeafScan(3,vec2(x,v),.84-.61*bud,n,color,rough,transmission);
        }
    } else if(material==23) {
        float v=clamp(st.y,0.,1.);
        float pigment=airNoise(p*13.1);
        float local=mod(st.x,32.);
        if(local>11.5 && local<12.5) {
            color=mix(vec3(.105,.072,.047),vec3(.253,.212,.121),pigment);
            rough=.54+.20*pocket;
        } else if(local>2. && local<6.) {
            float side=local-4.,edge=abs(side);
            float spine=1.-smoothstep(.018,.057+fwidth(side),edge);
            float lane=v*9.-edge*(1.10+.77*v)+.22*(pigment-.5);
            float vein=vaultVein(lane,.042)*smoothstep(.035,.16,edge)*(1.-.27*edge);
            float forks=vaultVein(lane+.81*max(0.,edge-.32),.026)*
                        smoothstep(.29,.51,edge)*(1.-smoothstep(.72,1.,edge));
            float wax=.57*airNoise(p*6.9)+.43*pigment;
            float old=step(64.,st.x);
            float scorch=old*smoothstep(.52,.96,v*.70+edge*.27+.28*(pigment-.44));
            float fine=airNoise(p*43.);
            color=mix(vec3(.145,.198,.112),vec3(.363,.398,.212),.53*wax+.47*pocket);
            color=mix(color,vec3(.414,.283,.142),scorch);
            if(!upper) color=mix(color,vec3(.404,.391,.234),.38);
            color*=.86+.21*fine+.07*wax;
            color+=vec3(.075,.071,.027)*spine+vec3(.052,.054,.023)*(vein+.45*forks);
            // Two rows of spore clusters follow the side veins of fertile pinnae.
            vec2 cell=vec2((edge-.47)*5.1,(fract(lane+.53)-.5)*2.3);
            float sori=(1.-smoothstep(.33,.70+fwidth(lane),length(cell)))*
                       smoothstep(.08,.22,v)*(1.-smoothstep(.75,.91,v))*
                       (1.-smoothstep(.18,.58,fwidth(lane)));
            sori*=(!upper && mod(floor(st.x/32.),2.)>.5)?1.:0.;
            color=mix(color,vec3(.40,.203,.089)*(.78+.33*fine),sori);
            n=reliefNormal(n,(upper?-.0017:.0028)*spine+.0013*vein+.0005*forks+
                             .00034*fine+.0023*sori);
            rough=(upper?.44-.13*wax:.58+.07*wax)+.17*scorch+.13*sori;
            transmission=(upper?.62:.77)*(1.-.71*spine)*(1.-.38*vein)*
                         (1.-.19*forks)*(1.-.56*scorch)*(1.-.75*sori);
            applyLeafScan(1,vec2(.5+.5*side,v),.78-.32*scorch,n,color,rough,transmission);
        } else {
            // Each fork starts at the same petiolule and subdivides toward the fan rim.
            float span=fract(st.x)-.5;
            float tier1=vaultVein(span*3.1+.19*sin(5.*v),.044);
            float tier2=vaultVein(span*6.2-.19*sin(6.*v+span*4.),.030)*smoothstep(.30,.54,v);
            float tier3=vaultVein(span*12.4+.12*sin(7.*v+span*9.),.021)*smoothstep(.63,.86,v);
            float veins=max(tier1,max(.78*tier2,.51*tier3));
            float old=step(15.,st.x),fresh=step(7.,st.x)*(1.-old);
            float dry=old*smoothstep(.48,.90,v+.32*(pigment-.52));
            vec3 mature=mix(vec3(.147,.227,.143),vec3(.30,.364,.212),.60*pigment+.40*pocket);
            vec3 copper=mix(vec3(.319,.161,.164),vec3(.508,.300,.219),.44*pigment+.56*v);
            color=mix(mature,copper,fresh);
            color=mix(color,vec3(.413,.319,.182),dry);
            if(!upper) color=mix(color,vec3(.421,.398,.237),.23);
            color+=vec3(.046,.049,.017)*veins;
            n=reliefNormal(n,.00055*veins*(upper?-1.:1.)+.00022*pigment);
            rough=(upper?.42:.63)+.16*dry+.07*pigment;
            transmission=(.61+.19*fresh)*(1.-.51*veins)*(1.-.62*dry);
        }
    } else {
        vec3 geom=n;
        float lithology=st.x;
        vec3 scan=vaultCover(rock,p/.69,geom);
        float value=dot(scan,vec3(.21,.72,.07));
        float crystal=airNoise(p*91.+lithology*25.);
        vec3 basalt=vec3(.265,.285,.293), slate=vec3(.345,.371,.359);
        vec3 host=mix(basalt,slate,smoothstep(.20,.66,lithology));
        host=mix(host,vec3(.54,.407,.291),smoothstep(.62,.85,lithology));
        host=mix(host,vec3(.72,.69,.63),smoothstep(.84,.99,lithology));
        host*=.43+1.06*value+.19*crystal;
        host*=.83+.27*airNoise(p*8.3+vec3(0.,lithology*17.,0.));
        // A sparse quartz intrusion follows one geological plane through the rock.
        float seam=reliefWeight-.49+.022*(airNoise(p*7.)-.5);
        float vein=(1.-smoothstep(.003,.010+fwidth(seam),abs(seam)))*
                   (1.-smoothstep(.018,.064,fwidth(seam)))*smoothstep(.66,.86,lithology);
        host=mix(host,vec3(.57,.557,.497)*(.82+.29*crystal),.82*vein);
        float wet=1.-smoothstep(.012,.34,p.y-seaHeight-.11*(pocket-.5));
        color=host*mix(1.,.59,wet);
        if(uHasNormal>.5) n=vaultMappedRelief(rockNormal,p/.69,geom,mix(.29,.12,wet));
        rough=mix(.67+.14*crystal,.17+.11*value,wet);
        // The vertex mask follows the raised cushion. Fine breakup exposes
        // grains at the ragged margin; the scour face stays glossy and bare.
        vec3 chart=p/.72+vec3(lithology*3.5,0.,lithology*2.);
        vec4 mat=uHasMeadow>.5?creekCushion(chart,geom):
                 vec4(uHasVaultMoss>.5?vaultCover(vaultMoss,chart,geom):vec3(.21,.23,.11),.5);
        float tuft=mat.a;
        float fringe=.37*(airNoise(p*16.)-.5)+.30*(airNoise(p*45.)-.5)+.67*(tuft-.46);
        float moss=smoothstep(.31,.54,st.y+fringe)*smoothstep(.006,.043,p.y-seaHeight);
        float luminance=dot(mat.rgb,vec3(.21,.72,.07));
        vec3 cushion=mix(mat.rgb,vec3(luminance)*vec3(.87,.95,.74),.22);
        cushion*=mix(.41,.77,smoothstep(.18,.76,tuft))*(.86+.16*pocket);
        color=mix(color,cushion,moss);
        if(uHasMeadow>.5) n=normalize(mix(n,reliefNormal(geom,.0024*tuft),moss));
        else if(uHasVaultMoss>.5) n=normalize(mix(n,vaultMossRelief(chart,geom),moss));
        rough=mix(rough,.90,moss);
        if(st.y>1.5) {
            float leaf=clamp(st.y-2.,0.,1.);
            color=mix(vec3(.102,.117,.053),vec3(.310,.326,.153),leaf)*(.82+.36*pocket);
            rough=.84;
        }
    }
    return true;
}
#undef vaultMoss
#undef vaultMossNormal
)GLSL";
} // namespace root_vault_materials
