#pragma once

// All distances are metres. Optical terms operate on linear radiance; auxiliary
// view textures use the same film curve as the main scene and are decoded first.
inline constexpr char waterMedium[] = R"GLSL(
uniform float uWaterSide, uWaterPass;
const float seaHeight=-2.8;
const float waterIndex=1.333;
const vec3 waterExtinction=vec3(.255,.102,.075);

vec3 waterDisplay(vec3 c) {
    c=max(c,vec3(0.));
    return pow(clamp((c*(2.51*c+.03))/(c*(2.43*c+.59)+.14),0.,1.),vec3(1./2.2));
}
vec3 waterRadiance(vec3 s) {
    vec3 v=pow(clamp(s,0.,.999),vec3(2.2));
    vec3 a=2.51-2.43*v,b=.03-.59*v;
    return max(vec3(0.),(sqrt(b*b+.56*a*v)-b)/(2.*a));
}
float waterDepth(vec3 point) {return max(0.,seaHeight-point.y);}
vec3 waterScatter(vec3 ray,float depth) {
    float forward=pow(max(0.,dot(ray,uSun)),3.);
    float daylight=exp(-.058*max(0.,depth));
    vec3 open=vec3(.0052,.045,.049)*(1.+.26*forward+.22*uSunbreak);
    return mix(vec3(.0015,.0050,.0075),open,daylight);
}
vec3 throughWater(vec3 radiance,float metres,vec3 ray,float depth,vec3 pathStart) {
    vec3 transmit=exp(-waterExtinction*max(0.,metres));
    vec3 result=radiance*transmit + waterScatter(ray,depth)*(1.-transmit);
    if (uSunbreak>.01 && metres>.10) {
        // Three samples through sunlit, suspended water. Project each point
        // onto the moving surface along the refracted sun direction; tilted
        // columns then remain anchored to the shoal as the observer turns.
        vec3 down=refract(-uSun,vec3(0.,1.,0.),1./waterIndex);
        float column=0.,limit=min(metres,36.);
        for(int i=0;i<3;++i) {
            vec3 p=pathStart+ray*(limit*(float(i)+.5)/3.);
            float d=waterDepth(p);
            vec2 foot=p.xz+d*down.xz/min(-.2,down.y)-vec2(.31,.14)*uWind*uTime;
            float swell=airNoise(vec3(foot*.19,2.6));
            float shaft=smoothstep(.54,.82,swell);
            column+=shaft*exp(-.12*d);
        }
        float phase=.25+.75*pow(max(0.,dot(ray,-down)),3.);
        result+=vec3(.013,.035,.031)*column/3.*phase*uSunbreak*(1.-exp(-.13*limit));
    }
    return result;
}

// Slope and Hessian of the same four wind-driven waves drive both reflection
// and sunlight focusing on the sea floor. Small facets fade in the far field.
struct WaterShape { vec2 slope; vec3 curvature; };
void addWaterWave(inout WaterShape s, vec2 d,float k,float amplitude,float phase) {
    s.slope+=d*amplitude*cos(phase);
    s.curvature-=vec3(d.x*d.x,d.x*d.y,d.y*d.y)*(amplitude*k*sin(phase));
}
WaterShape waterShape(vec2 p,float footprint) {
    WaterShape s=WaterShape(vec2(0.),vec3(0.));
    float strength=clamp(uWind,0.,2.5), t=uTime*sqrt(strength);
    float energy=min(1.6,strength);
    float crossing=sin(p.y*.133+p.x*.201-t*.23);
    vec2 a=vec2(.868,.496), b=vec2(.499,.867), c=vec2(.958,-.287), d=vec2(-.221,.975);
    float chop=.86*sin(dot(p,vec2(.43,-.24))+.61*crossing-.28*t)+.53*sin(.29*p.y+.15*p.x+.31*t);
    addWaterWave(s,a,.83,.059*energy/(1.+.55*footprint), .83*dot(a,p)-1.83*t+.43*crossing);
    addWaterWave(s,b,2.14,.052*energy/(1.+1.3*footprint),2.14*dot(b,p)-3.13*t-.75*crossing);
    addWaterWave(s,c,6.7,.047*energy/(1.+4.*footprint),6.7*dot(c,p)-5.9*t+1.16*crossing+chop);
    addWaterWave(s,d,16.2,.031*energy/(1.+14.*footprint),16.2*dot(d,p)-8.1*t+.82*crossing-1.51*chop);
    return s;
}
vec3 surfaceNormal(vec2 p,float footprint) {
    vec2 slope=waterShape(p,footprint).slope;
    return normalize(vec3(-slope.x,1.,-slope.y));
}
// Fresnel for unpolarized light, including total internal reflection.
float interfaceFresnel(float incidentCos,float n1,float n2) {
    float c=clamp(incidentCos,.0001,1.);
    float sin2=(n1*n1)/(n2*n2)*(1.-c*c);
    if(sin2>=1.) return 1.;
    float t=sqrt(1.-sin2);
    vec2 r=vec2(n1*c-n2*t,n1*t-n2*c)/vec2(n1*c+n2*t,n1*t+n2*c);
    return .5*dot(r,r);
}
float waterCaustic(vec3 point) {
    float depth=waterDepth(point);
    vec3 direct=refract(-uSun,vec3(0.,1.,0.),1./waterIndex);
    vec2 surface=point.xz+depth*direct.xz/min(-.15,direct.y);
    float travel=min(depth,9.)*(1.-1./waterIndex)/max(.35,-direct.y);
    vec2 arrival=surface-travel*waterShape(surface,.02).slope;
    vec3 h=waterShape(arrival,.02).curvature;
    float determinant=(1.+travel*h.x)*(1.+travel*h.z)-travel*travel*h.y*h.y;
    float focus=clamp(1./max(abs(determinant),.45),.63,1.78);
    return mix(1.,focus,.74*smoothstep(.12,.85,depth)*exp(-.095*depth));
}
bool viewFromWater() {return uWaterSide < 0.;}
bool targetContainsWater() {return uWaterPass>1.5 ? !viewFromWater() : viewFromWater();}

vec3 wetSky(vec3 ray) {
    float depth=waterDepth(uEye);
    vec3 dark=waterScatter(ray,depth+8.);
    // The mesh normally draws the interface. A ray crossing it inside the
    // camera near clip still sees the refracted window instead of bare air.
    if(uWaterPass<.5 && ray.y>.01) {
        float travel=depth/ray.y;
        vec3 face=-surfaceNormal((uEye+ray*travel).xz,.06);
        vec3 escape=refract(ray,face,waterIndex);
        if(dot(escape,escape)>.01) {
            float f=interfaceFresnel(dot(-ray,face),waterIndex,1.);
            vec3 sky=uHasSky>.5?photoSky(escape,1.):stormHorizon(escape);
            dark=throughWater(mix(waterRadiance(sky),dark,f),travel,ray,.5*depth,uEye);
        }
    }
    return waterDisplay(dark);
}
)GLSL";

inline constexpr char waterSurface[] = R"GLSL(
uniform sampler2D waterTransmission,waterTransmissionDepth;
uniform vec3 uForward,uRight,uUp;
uniform float uAspect,uTan;

vec2 waterProject(vec3 offset) {
    float front=dot(offset,uForward);
    return front<=.001 ? vec2(-2.) : .5+.5*vec2(dot(offset,uRight)/uAspect,dot(offset,uUp))/(uTan*front);
}
float onWaterScreen(vec2 point) {
    vec2 edge=min(point,1.-point);
    return smoothstep(.002,.025,min(edge.x,edge.y));
}
float transmissionDistance(vec2 point) {
    float z=texture(waterTransmissionDepth,clamp(point,.001,.999)).r;
    return .08*2000./max(.08,2000.-z*(2000.-.08));
}
vec3 waterInterface(vec3 point,vec3 toEye) {
    bool below=viewFromWater();
    float distanceToSurface=length(point-uEye);
    vec2 uvScreen=gl_FragCoord.xy/max(uViewport,vec2(1.));
    float footprint=clamp(max(length(dFdx(point.xz)),length(dFdy(point.xz))),.002,18.);
    vec3 n=surfaceNormal(point.xz,footprint),face=below?-n:n,incident=-toEye;
    float fresnel=interfaceFresnel(dot(toEye,face),below?waterIndex:1.,below?1.:waterIndex);
    vec3 refracted=refract(incident,face,below?waterIndex:1./waterIndex);

    // The planar mirror already has the correct view transform. Offset its
    // ray by the local wave slope in camera coordinates.
    vec3 level=reflect(incident,vec3(0.,1.,0.)),actual=reflect(incident,n);
    vec3 change=actual-level;
    vec2 distortion=vec2(dot(change,uRight)/uAspect,dot(change,uUp))/(2.*uTan);
    vec2 mirrorUV=uvScreen+clamp(distortion,vec2(-.066),vec2(.066))*.57;
    vec3 reflected=waterRadiance(texture(waterReflection,clamp(mirrorUV,.001,.999)).rgb);
    if(below) {
        vec3 transmission=vec3(0.);
        if(dot(refracted,refracted)>.001) {
            // Looking up from water, the visible sky is compressed into the
            // 97-degree Snell window. Sample only rays inside that cone.
            vec3 sky=uHasSky>.5?photoSky(refracted,1.):stormHorizon(refracted);
            vec2 airUV=waterProject(point-uEye+refracted*190.);
            transmission=mix(waterRadiance(sky),waterRadiance(texture(waterTransmission,clamp(airUV,.001,.999)).rgb),onWaterScreen(airUV));
        }
        return waterDisplay(throughWater(mix(transmission,reflected,fresnel),
                            distanceToSurface,incident,.5*waterDepth(uEye),uEye));
    }

    // Estimate the bottom depth at the original screen ray, then reproject
    // along the refracted ray and refine once with the actual bottom sample.
    float axial=transmissionDistance(uvScreen);
    float straight=axial/max(.04,dot(incident,uForward));
    float depth=clamp((straight-distanceToSurface)*max(.018,-incident.y),.02,30.);
    vec2 bedUV=waterProject(point-uEye+refracted*depth/max(.12,-refracted.y));
    float bedZ=transmissionDistance(bedUV);
    vec2 ndc=bedUV*2.-1.;
    vec3 cameraRay=uForward+uRight*(uTan*uAspect*ndc.x)+uUp*(uTan*ndc.y);
    depth=clamp(seaHeight-(uEye+cameraRay*bedZ).y,.02,40.);
    float depthAlong=depth/max(.12,-refracted.y);
    vec3 bottom=waterRadiance(texture(waterTransmission,clamp(bedUV,.001,.999)).rgb);
    vec3 transmitted=throughWater(bottom,depthAlong,refracted,depth*.5,point);
    transmitted=mix(waterScatter(refracted,3.),transmitted,onWaterScreen(bedUV)*(1.-smoothstep(1700.,1940.,bedZ)));
    // A finite specular lobe gives small facets a solar glint under broken cloud.
    float glint=pow(max(0.,dot(actual,uSun)),mix(790.,220.,clamp(uWind*.75,0.,1.)));
    vec3 highlight=vec3(1.40,1.12,.76)*glint*cloudShade(point)*(.12+.88*uSunbreak);
    return waterDisplay(mix(transmitted,reflected,fresnel)+highlight);
}

vec3 submergedLight(vec3 lit,vec3 point,vec3 normal) {
    float depth=waterDepth(point);
    vec3 direct=refract(-uSun,vec3(0.,1.,0.),1./waterIndex);
    float focus=waterCaustic(point);
    float beam=cloudShade(point)*(.18+.82*uSunbreak)*max(0.,dot(normal,-direct));
    // Incoming illumination crosses the column once before reaching the rock.
    return lit*exp(-vec3(.16,.070,.049)*depth/max(.4,-direct.y))*mix(1.,focus,beam);
}
float submergedPath(vec3 point) {
    float here=waterDepth(uEye),there=waterDepth(point);
    float distanceToPoint=length(point-uEye);
    if(here>0. && there>0.) return distanceToPoint;
    return distanceToPoint*clamp((here+there)/max(.001,abs(point.y-uEye.y)),0.,1.);
}
)GLSL";
