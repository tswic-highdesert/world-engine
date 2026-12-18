#pragma once

namespace planet::marine_life {

// Vertex-stage point-skeleton skinning for instanced marine fauna.
// Uses SSBO binding 15 so each individual in a specimen batch carries its own
// independent 48-bone point-skeleton palette while sharing the same VAO/LODs
// and screen-door LOD coverage crossfade.
inline constexpr char marineSkinVertexGLSL[] = R"GLSL(
layout(std430, binding = 15) readonly buffer MarineSkinPalettes {
  mat4 marineSkinBones[];
};
uniform int marineBoneStride;

mat4 marineSkinMatrix(uvec4 joints, vec4 weights) {
  uint base = uint(gl_InstanceID) * uint(marineBoneStride);
  return weights.x * marineSkinBones[base + joints.x]
       + weights.y * marineSkinBones[base + joints.y]
       + weights.z * marineSkinBones[base + joints.z]
       + weights.w * marineSkinBones[base + joints.w];
}

// Cofactor matrix (det(m) * transpose(inverse(m))): preserves exact smooth
// normals across rigid bone transforms and gentle volume-preserving mantle
// pulse without division or NaN risk.
mat3 marineNormalMatrix(mat3 m) {
  return mat3(
    cross(m[1], m[2]),
    cross(m[2], m[0]),
    cross(m[0], m[1])
  );
}

void applyMarineSkeleton(inout vec3 pos, inout vec3 normal, inout vec3 tangent,
                         uvec4 joints, vec4 weights) {
  if (marineBoneStride <= 0) return;
  mat4 skin = marineSkinMatrix(joints, weights);
  pos = (skin * vec4(pos, 1.0)).xyz;
  mat3 m3 = mat3(skin);
  vec3 nDef = marineNormalMatrix(m3) * normal;
  if (dot(nDef, nDef) > 1e-12) normal = normalize(nDef);
  vec3 tDef = m3 * tangent;
  tDef -= normal * dot(tDef, normal);
  if (dot(tDef, tDef) > 1e-12) tangent = normalize(tDef);
}

vec3 applyMarineSkeletonPos(vec3 pos, uvec4 joints, vec4 weights) {
  if (marineBoneStride <= 0) return pos;
  return (marineSkinMatrix(joints, weights) * vec4(pos, 1.0)).xyz;
}
)GLSL";

// Analytic fragment bioluminescence wave synced to point-skeleton spine/lure
// motion. Adds zero texture samplers (Mesa/AMD 32-sampler compliance).
inline constexpr char marineBiolumFragmentGLSL[] = R"GLSL(
uniform int marineGlowKind;

vec3 marineBiolumModulate(vec3 localPos, vec3 glow, float t) {
  if (marineGlowKind == 1) {
    // Abyssal leviathan eel: restrained warm-amber & pale-cyan lateral photophore
    // pinpricks rippling head-to-tail along the dark obsidian-indigo ribbon flank.
    float wave = 0.5 + 0.5 * sin(t * 2.15 - localPos.z * 0.65);
    float flank = smoothstep(0.18, 0.62, abs(localPos.x)) * (1.0 - smoothstep(0.32, 0.72, abs(localPos.y)));
    float pulse = mix(0.55, 1.28, wave * wave);
    vec3 poreTint = mix(vec3(0.45, 0.72, 0.95), vec3(0.95, 0.72, 0.28), 0.52);
    return glow * poreTint * pulse + vec3(0.16, 0.54, 0.78) * (0.04 * flank * wave * wave) * step(0.012, dot(glow, vec3(1.0)));
  }
  if (marineGlowKind == 2) {
    // Abyssal angler predator: piercing electric-cyan esca-lure beacon at the arched tip.
    float lureMask = smoothstep(0.048, 0.105, localPos.y) * smoothstep(-0.085, -0.195, localPos.z);
    float beat = 0.78 + 0.22 * sin(t * 3.1 + localPos.z * 12.0);
    return glow * mix(0.85, 2.45, lureMask * beat) + vec3(0.36, 5.8, 8.6) * (lureMask * beat);
  }
  if (marineGlowKind == 3) {
    // Canyon eel prowler: delicate pinpoint pale-teal lateral pore spots along +Z.
    float wave = 0.5 + 0.5 * sin(t * 3.10 - localPos.z * 2.1);
    return glow * mix(0.58, 1.25, wave * wave);
  }
  if (marineGlowKind == 4) {
    // Abyssal dumbo octopod: soft translucent golden-amber internal core luminescence
    // tapering gently down into sheer trailing arm tips.
    float jet = 0.5 + 0.5 * sin(t * 1.65 - localPos.y * 8.0);
    float core = smoothstep(-0.14, 0.09, localPos.y);
    return glow * mix(0.52, 1.12, core) * mix(0.86, 1.22, jet);
  }
  if (marineGlowKind == 5) {
    // Electric-cyan bioluminescent sea pen variant: remap warm emissive mask to pure electric cyan-blue.
    float lum = max(glow.r, max(glow.g, glow.b));
    float pulse = 0.84 + 0.16 * sin(t * 1.9 + localPos.y * 14.0);
    return vec3(0.06, 1.55, 2.35) * (lum * pulse);
  }
  return glow;
}
)GLSL";

} // namespace planet::marine_life
