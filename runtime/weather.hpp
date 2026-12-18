#pragma once

// Shared by the sky and surface programs. Coordinates are metres; the wind
// translates the same density field used for cloud lighting and shadows.
inline constexpr char weatherField[] = R"GLSL(
uniform float uTime, uWind, uSunbreak;
uniform vec3 uEye, uSun;
uniform sampler2D skyTexture;
uniform float uHasSky, uSkyRotation;
vec2 skyUv(vec3 direction) {
    return vec2(fract(atan(direction.z,direction.x)/6.283185+.5+uSkyRotation),.5+asin(clamp(direction.y,-1.,1.))/3.141593);
}
vec3 photoSky(vec3 ray, float lod) {
    // Very distant cloud layers move more slowly across the same field of view.
    vec3 drift=vec3(.00029,-.000025,.00008)*sin(uTime*uWind*.019)*52.6;
    vec3 sky=textureLod(skyTexture,skyUv(normalize(ray-drift)),lod).rgb;
    return sky;
}

vec4 latticeHash(vec4 n) {
    uvec4 k=uvec4(ivec4(n));
    k^=k>>16u;
    k*=2246822519u;
    k^=k>>13u;
    k*=3266489917u;
    k^=k>>16u;
    return vec4(k>>8u)*(1./16777216.);
}

float airNoise(vec3 p) {
    vec3 cell = floor(p), t = fract(p);
    t = t * t * (3. - 2. * t);
    float address = dot(cell, vec3(1., 37., 157.));
    vec4 plane = address + vec4(0., 37., 157., 194.);
    vec4 h = mix(latticeHash(plane), latticeHash(plane + 1.), t.x);
    return mix(mix(h.x,h.y,t.y), mix(h.z,h.w,t.y), t.z);
}

vec3 nextOctave(vec3 p) {
    // Rotate the horizontal axes to avoid lattice-aligned cloud streaks.
    return vec3(p.x*.83-p.z*.56, p.y, p.x*.56+p.z*.83) * 2.06 + vec3(17.3,9.4,27.8);
}

float cloudNoise(vec3 p) {
    float n=.54*airNoise(p); p=nextOctave(p);
    n+=.27*airNoise(p); p=nextOctave(p);
    n+=.13*airNoise(p); p=nextOctave(p);
    return n+.06*airNoise(p);
}

vec3 airCoordinates(vec3 p) {
    return p - vec3(3.65,0.,.86) * (uTime*uWind);
}

float lightBreak(vec2 xz) {
    vec2 center = normalize(uSun.xz)*440.;
    vec2 d = (xz-center)/vec2(162.,186.);
    return exp(-dot(d,d));
}

float cloudDensity(vec3 world) {
    vec3 p=airCoordinates(world);
    vec3 q = p*vec3(.011,.018,.012);
    float shape=cloudNoise(q+vec3(6.1,.3,2.7));
    float base=78.+27.*airNoise(p*.006);
    float floorFade=smoothstep(base-18.,base+25.,world.y);
    float ceiling=1.-smoothstep(164.,222.,world.y);
    vec2 opening=(p.xz-vec2(-27.,-87.)-uSun.xz*(112./max(.15,uSun.y)))/vec2(250.,200.);
    float coverage=shape + .35*floorFade*ceiling - .73 - .29*lightBreak(p.xz)
                   - .50*uSunbreak*exp(-dot(opening,opening));
    return clamp(coverage*2.35,0.,1.)*floorFade*ceiling;
}

// The projected footprint of the lower deck is inexpensive enough to query
// for every visible point on a mountain.
float cloudShade(vec3 world) {
    vec3 hit=world+uSun*max(0.,(112.-world.y)/max(.15,uSun.y));
    float cover=cloudDensity(hit);
    return mix(.87+.13*uSunbreak,.22,smoothstep(.012,.33,cover));
}

vec3 stormHorizon(vec3 ray) {
    float sunward=pow(max(0.,dot(normalize(ray.xz+vec2(.0001)),normalize(uSun.xz))),5.);
    float slit=exp(-pow((ray.y-.078)/.095,2.));
    return mix(vec3(.53,.59,.62),vec3(.89,.74,.57),sunward*(.40+.60*slit));
}

float valleyMist(vec3 world) {
    vec3 p=airCoordinates(world);
    float bandHeight=15.+12.*airNoise(p*vec3(.013,.003,.01));
    float nearWater=1.-smoothstep(55.,160.,abs(world.z+110.));
    float band=exp(-pow((world.y-bandHeight)/(6.+9.*nearWater),2.));
    float pockets=smoothstep(.28,.71,cloudNoise(p*vec3(.016,.039,.012)+vec3(1.,4.,3.)));
    // Low streamers and a higher, warmer cloud collar drifting across alpine faces.
    float crestHeight=66.+19.*airNoise(p*vec3(.014,.002,.017));
    float ridge=exp(-pow((world.y-crestHeight)/9.8,2.))*smoothstep(120.,245.,-world.z);
    // Moist air condenses at the horn and shears into a thin lee-side banner.
    float downwind=world.x+35.;
    float lee=smoothstep(-10.,7.,downwind)*(1.-smoothstep(32.,110.,downwind));
    vec2 crestOffset=vec2((world.z+289.-downwind*.17)/22.,
                          (world.y-105.+downwind*.12)/7.5);
    float banner=lee*exp(-dot(crestOffset,crestOffset));
    return pockets*(band*(.001+.0052*nearWater)+ridge*.013+banner*.043);
}

vec3 stormSky(vec3 ray) {
    float up=max(0.,ray.y);
    vec3 horizon=stormHorizon(ray);
    vec3 high=mix(horizon,vec3(.34,.41,.50),smoothstep(.035,.70,up));

    // High overcast behind the lower, torn deck. Its directional illumination
    // stays broad even where direct sun disappears behind a scud bank.
    vec3 upperPoint=uEye+ray*(625./max(.12,ray.y));
    float highCloud=cloudNoise(airCoordinates(upperPoint)*vec3(.0025,.0014,.0032));
    float light=pow(max(0.,dot(ray,uSun)),10.);
    high+=vec3(.16,.15,.13)*light+vec3(.12,.11,.10)*(highCloud-.44);
    if(uHasSky>.5) {
        vec3 photo=photoSky(ray,0.);
        float band=exp(-pow((ray.y-.12)/.095,2.));
        float sunward=pow(max(0.,dot(normalize(ray.xz),normalize(uSun.xz))),7.);
        high=mix(photo,horizon,band*(.17+.23*sunward));
        float gap=exp(-pow((ray.y-.235)/.105,2.))*sunward;
        float bright=smoothstep(.38,.71,dot(photo,vec3(.21,.72,.07)));
        high+=vec3(.069,.031,.003)*light*(band+gap*bright);
        high*=mix(vec3(.97,.985,1.),vec3(.83,.88,.91),smoothstep(.32,.85,ray.y));
    }
    float towardSun=max(0.,dot(ray,uSun));
    high+=uSunbreak*vec3(.41,.32,.20)*pow(towardSun,25.);
    high=mix(high,vec3(1.,.96,.83),uSunbreak*smoothstep(.9994,.99998,towardSun));
    if (ray.y<=.017) return high;

    float entry=max(0.,(59.-uEye.y)/ray.y);
    float exitDist=min(2600.,(222.-uEye.y)/ray.y);
    if (exitDist<=entry) return high;
    const int steps=28;
    float rayOffset=fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));
    float nearHorizon=mix(.28,1.,smoothstep(.07,.31,ray.y));
    float stepSize=(exitDist-entry)/float(steps);
    float through=1.;
    vec3 scattered=vec3(0.);
    for(int i=0;i<steps;i++) {
        vec3 samplePos=uEye+ray*(entry+(float(i)+.20+.6*rayOffset)*stepSize);
        float d=cloudDensity(samplePos);
        if(d>.008) {
            float atLight=cloudDensity(samplePos+uSun*28.);
            float edge=clamp(.53+1.9*(d-atLight)-.48*atLight,0.,1.);
            float top=smoothstep(68.,202.,samplePos.y);
            vec3 shadow=mix(vec3(.155,.191,.226),vec3(.40,.45,.49),top);
            vec3 silver=mix(vec3(.54,.57,.58),vec3(.81,.78,.73),light);
            vec3 scatter=mix(shadow,silver,edge*.76);
            float farHaze=1.-exp(-length(samplePos-uEye)*.00027);
            scatter=mix(scatter,horizon,farHaze);
            scatter=mix(scatter,high,.22);
            float opacity=1.-exp(-d*stepSize*.022*nearHorizon);
            scattered+=through*opacity*scatter;
            through*=1.-opacity;
            if(through<.014) break;
        }
    }
    return scattered+through*high;
}
)GLSL";
