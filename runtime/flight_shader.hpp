#pragma once
#include "flight_state.hpp"
#include <cmath>

// Cliff Runner pose and surface. poseRunner() runs in the scene vertex shader
// on kinds 70..74 with the raw vertex attributes, so every vertex reads its
// own rig label from texcoord (see flight_mesh.hpp):
//   70 sculpt   floor(u) 0 torso, 1..4 limb FL FR HL HR, 5 head group
//               fract(u) share of the bone pose, v place along the limb
//   71 ears, 73 eyes and nose   head group
//   72 wings    u panel around the wrist plus place across it, v wrist to rim
//   74 tail     u angle around the tail, v root to tip
// Positions are body-local in metres (+X right, +Y up, -Z forward) until the
// last step maps them through the BodyFrame uniforms.

// The rig core below is one text used twice: as GLSL inside poseRunner() and
// as C++ inside cliff_flight::glsl::RigMirror. The wing tips that flight,
// sound and mist take from the CPU are therefore the drawn ones. Keep the
// core within what both languages share: float, vec3, vec3(x, y, z),
// vec3 + - vec3, vec3 * float, single components, the functions in namespace
// glsl, and block comments only.
#define CLIFF_RUNNER_RIG_CORE                                                  \
  const float rigPi = 3.14159265;                                              \
  const float rigCenterX = 0.0;                                                \
  const float rigShoulderZ = -.083;                                            \
  const float rigHipZ = .095;                                                  \
  /* Rest landmarks in metres. Digit II is also the flight/audio tip. */       \
  const vec3 wingWrist = vec3(.355, .170, -.126);                              \
  const vec3 wingShoulder = vec3(.034, .126, -.070);                           \
  const vec3 wingTipRest = vec3(1.008, -.035, .174);                           \
  const vec3 wingReach = wingTipRest - wingWrist;                              \
  const float tipSpan = pow(dot(wingReach, wingReach), .5);                    \
  const float armSpan = pow(dot(wingWrist - wingShoulder,                      \
                                wingWrist - wingShoulder), .5);                \
  const vec3 armRest = (wingWrist - wingShoulder) * (1. / armSpan);            \
  const vec3 foldTip = vec3(.040, .124, .204);                                 \
  const vec3 handNormal = vec3(.2079, .9435, .2581);                           \
  const vec3 handChord = vec3(-.4038, -.1576, .9012);                          \
  /* Stowing turns the arm about armStow and the hand about handStow by these  \
     angles while the elbow folds the arm to armStowSpan of its length. */     \
  const vec3 armStow = vec3(.1690, -.9798, -.1074);                            \
  const float armStowTurn = 2.0606;                                            \
  const float armStowSpan = .1773;                                             \
  const vec3 handStow = vec3(-.8763, .4025, .2649);                            \
  const float handStowTurn = 1.8524;                                           \
  vec3 rigTurn(vec3 v, vec3 axis, float angle) {                               \
    float c = cos(angle);                                                      \
    float s = sin(angle);                                                      \
    return v * c + cross(axis, v) * s + axis * (dot(axis, v) * (1. - c));      \
  }                                                                            \
  float rigCoil() { return clamp(uRunnerSpring.x, 0., 1.); }                   \
  float rigRelease() { return smoothstep(.14, .48, uRunnerSpring.y); }         \
  float rigCatch() { return smoothstep(.02, .40, uRunnerSpring.z); }           \
  /* Trunk stations run 0 at the shoulder girdle to 1 at the pelvis. */        \
  float spineWave(float s) { return cos(rigPi * clamp(s, 0., 1.)); }           \
  float spineWaveSlope(float s) {                                              \
    return (s > 0. && s < 1.) ? -rigPi * sin(rigPi * s) : 0.;                  \
  }                                                                            \
  float spineLobe(float s) {                                                   \
    if (s < 0.)                                                                \
      return -.55 * tanh(-rigPi * s / .55);                                    \
    if (s > 1.)                                                                \
      return -.55 * tanh(rigPi * (s - 1.) / .55);                              \
    return sin(rigPi * s);                                                     \
  }                                                                            \
  float spineLobeSlope(float s) {                                              \
    float t = tanh(rigPi * (s < 0. ? -s : s - 1.) / .55);                      \
    if (s < 0.)                                                                \
      return rigPi * (1. - t * t);                                             \
    if (s > 1.)                                                                \
      return -rigPi * (1. - t * t);                                            \
    return rigPi * cos(rigPi * s);                                             \
  }                                                                            \
  float spineCurl() {                                                          \
    float landSquash = clamp(uRunnerExpr.z, 0., 1.);                           \
    float skid = clamp(uRunnerClimbTail.w, 0., 1.);                            \
    return clamp(uRunnerCurve.y, -1.5, 1.5) + .45 * rigCoil() -                \
           .40 * rigRelease() + .30 * rigCatch() +                             \
           .26 * landSquash + .34 * skid;                                      \
  }                                                                            \
  /* x sway, y arch, z roll of the cross-section at trunk station z. */        \
  vec3 spineBend(float z, float gain) {                                        \
    float s = (z - rigShoulderZ) / (rigHipZ - rigShoulderZ);                   \
    float curl = spineCurl();                                                  \
    /* A coat shaken dry: a twist that starts at the head and runs down the    \
       spine to the tail, each station turning against the one before. */      \
    float shake = clamp(uRunnerLife.x, 0., 1.) * .30 *                         \
                  sin(uRunnerLife.y - 4.6 * clamp(s, -.8, 2.4));               \
    return vec3(.022 * clamp(uRunnerCurve.x, -1.5, 1.5), .030 * curl,          \
                .22 * clamp(uRunnerCurve.z, -1.5, 1.5) * spineWave(s) +        \
                    shake) *                                                   \
           gain;                                                               \
  }                                                                            \
  /* Carry a point with the trunk cross-section at station z. The arch moves   \
     nothing at either girdle, while the longitudinal accordion compresses     \
     the trunk on gather and stretches it on extend. */                        \
  vec3 spineStation(vec3 p, float z, float gain) {                             \
    float span = rigHipZ - rigShoulderZ;                                       \
    float s = (z - rigShoulderZ) / span;                                       \
    float curl = spineCurl();                                                  \
    vec3 bend = spineBend(z, gain);                                            \
    float landSquash = clamp(uRunnerExpr.z, 0., 1.);                           \
    float skid = clamp(uRunnerClimbTail.w, 0., 1.);                            \
    float wHind = smoothstep(0., 1., s);                                       \
    float wFore = 1. - wHind;                                                  \
    float dw = (s > 0. && s < 1.) ? 6. * s * (1. - s) : 0.;                    \
    float dropY = (-.022 * landSquash * (.45 + .55 * wFore) +                  \
                   skid * (.011 * wFore - .028 * wHind)) *                     \
                  gain;                                                        \
    float accordion = -.016 * curl * (wHind - wFore) * gain;                   \
    float shiftZ = (-.008 * landSquash * wFore + .014 * skid) * gain +         \
                   accordion;                                                  \
    float yawTilt = bend.x * spineWaveSlope(s) / span;                         \
    float pitchTilt = (bend.y * spineLobeSlope(s) +                            \
                       (.0121 * landSquash - .039 * skid) * dw * gain) /       \
                      span;                                                    \
    float c = cos(bend.z);                                                     \
    float sn = sin(bend.z);                                                    \
    vec3 q = vec3(p.x - rigCenterX, p.y, p.z - z);                             \
    q = vec3(q.x * c + q.y * sn, q.y * c - q.x * sn, q.z);                     \
    return vec3(rigCenterX + bend.x * spineWave(s) + q.x + q.z * yawTilt,      \
                bend.y * spineLobe(s) + dropY + q.y + q.z * pitchTilt,         \
                z + shiftZ + q.z - q.x * yawTilt - q.y * pitchTilt);           \
  }                                                                            \
  vec3 spineTurn(vec3 n, float z, float gain) {                                \
    float span = rigHipZ - rigShoulderZ;                                       \
    float s = (z - rigShoulderZ) / span;                                       \
    vec3 bend = spineBend(z, gain);                                            \
    float landSquash = clamp(uRunnerExpr.z, 0., 1.);                           \
    float skid = clamp(uRunnerClimbTail.w, 0., 1.);                            \
    float dw = (s > 0. && s < 1.) ? 6. * s * (1. - s) : 0.;                    \
    float yawTilt = bend.x * spineWaveSlope(s) / span;                         \
    float pitchTilt = (bend.y * spineLobeSlope(s) +                            \
                       (.0121 * landSquash - .039 * skid) * dw * gain) /       \
                      span;                                                    \
    float c = cos(bend.z);                                                     \
    float sn = sin(bend.z);                                                    \
    vec3 q = vec3(n.x * c + n.y * sn, n.y * c - n.x * sn, n.z);                \
    return vec3(q.x + q.z * yawTilt, q.y + q.z * pitchTilt,                    \
                q.z - q.x * yawTilt - q.y * pitchTilt);                        \
  }                                                                            \
  /* Half-width of wingless Tripo rib cage and haunch about x=0. Stowed wings  \
     rest flush outside this envelope without clipping the furred flanks. */   \
  float flankWidth(float y, float z) {                                         \
    float shoulder = .061 * exp(-(z + .070) * (z + .070) / .0065);             \
    float waist = .050 + .009 * exp(-(z - .085) * (z - .085) / .0045);         \
    float core = max(waist, shoulder) * (1. - .22 * smoothstep(.10, .18, z));  \
    float t = clamp((y - .074) / .076, -1., 1.);                               \
    float shape = pow(max(0., 1. - pow(abs(t), 2.4)), .42);                    \
    return core * shape + .004;                                                \
  }                                                                            \
  /* Wing skeleton of the right wing. The left wing mirrors x through side. */ \
  struct WingRig {                                                             \
    vec3 wrist;                                                                \
    vec3 armAxis;                                                              \
    vec3 lift;                                                                 \
    float armFold;                                                             \
    float armTwist;                                                            \
    float armSweep;                                                            \
    float armRise;                                                             \
    float armLength;                                                           \
    float handFold;                                                            \
    float handBend;                                                            \
    float handSweep;                                                           \
    float fanClose;                                                            \
    float bow;                                                                 \
    float stowed;                                                              \
    float hug;                                                                 \
  };                                                                           \
  /* Shoulder: stow against the flank, twist about the arm, sweep aft, rise.   \
   */                                                                          \
  vec3 wingArmTurn(WingRig r, vec3 v) {                                        \
    v = rigTurn(v, armStow, r.armFold);                                        \
    v = rigTurn(v, r.armAxis, r.armTwist);                                     \
    float c = cos(r.armSweep);                                                 \
    float s = sin(r.armSweep);                                                 \
    v = vec3(v.x * c - v.z * s, v.y, v.x * s + v.z * c);                       \
    c = cos(r.armRise);                                                        \
    s = sin(r.armRise);                                                        \
    return vec3(v.x * c - v.y * s, v.x * s + v.y * c, v.z);                    \
  }                                                                            \
  /* Wrist: lift the hand, sweep it aft in its own plane, fold it along the    \
   * arm. */                                                                   \
  vec3 wingHandTurn(WingRig r, vec3 v) {                                       \
    v = rigTurn(v, handChord, r.handBend);                                     \
    v = rigTurn(v, handNormal, -r.handSweep);                                  \
    return rigTurn(v, handStow, r.handFold);                                   \
  }                                                                            \
  /* A point of the hand. rel is its rest offset from the wrist, fan its angle \
     from the leading finger in the hand plane, held what remains when closed. \
   */                                                                          \
  vec3 wingFinger(WingRig r, vec3 rel, float fan, float held) {                \
    rel = rigTurn(rel, handNormal, r.fanClose * (fan - held));                 \
    return wingArmTurn(r, wingHandTurn(r, rel));                               \
  }                                                                            \
  WingRig wingRig(float side) {                                                \
    WingRig r;                                                                 \
    float phase = uRunnerWing.x;                                               \
    float effort = clamp(uRunnerWing.y, 0., 1.5);                              \
    float rawSpread = clamp(uRunnerWing.z, 0., 1.);                            \
    float balanceFlare = clamp(uRunnerClimbTail.z, 0., 1.);                    \
    float wallBack = clamp(uRunnerExpr.w, 0., 1.);                             \
    float spread = clamp(rawSpread + (1. - rawSpread) * .24 * balanceFlare,    \
                         0., 1.);                                              \
    float brake = clamp(uRunnerMuscle.x, 0., 1.);                              \
    float load = clamp(uRunnerMuscle.y, 0., 2.5);                              \
    float steer = clamp(uRunnerMuscle.z, -1., 1.);                             \
    float sweep = clamp(uRunnerAero.x, 0., 1.);                                \
    float flex = clamp(uRunnerAero.y, -1., 2.);                                \
    float trim = clamp(side < 0. ? uRunnerTrim.x : uRunnerTrim.y, -1., 1.);    \
    float inner = max(0., side * steer);                                       \
    float outer = max(0., -side * steer);                                      \
    /* A bird's beat. The power stroke runs from the top at phase 0 to the    \
       bottom at pi with the wing at full span, driven down and forward. The  \
       recovery brings it back up and aft: the elbow rises first, the wrist   \
       folds the hand in behind it to shed span and drag, and just before     \
       the top the hand snaps open, forward and outward, into the next        \
       stroke. Seen from the side the tip draws a figure of eight. */         \
    float down = max(0., sin(phase));                                          \
    float rising = max(0., -sin(phase));                                       \
    float tuck = effort * pow(rising, 1.15) * (1. - .42 * cos(phase));         \
    float snap = effort * pow(max(0., cos(phase + .32)), 8.);                  \
    /* Gliding, the arm reaches a little forward of the shoulder and the hand \
       trails back from the wrist, as a falcon carries its wings. */          \
    float glide = (1. - min(effort, 1.)) * (1. - brake);                       \
    /* Folding closes the finger fan first. The wrist then flexes ahead of     \
       the arm, which tucks last and lays the hand against the flank. */       \
    float fanOpen = smoothstep(.42, .96, spread);                              \
    float handOpen = smoothstep(.10, .80, spread);                             \
    float armOpen = smoothstep(0., .72, spread);                               \
    r.stowed = 1. - armOpen;                                                   \
    r.hug = max(smoothstep(0., .6, r.stowed), .9 * sweep);                     \
    r.fanClose = clamp(1. - fanOpen +                                          \
                           fanOpen * (.88 * sweep + .42 * tuck + .20 * inner - \
                                      .12 * brake - .08 * effort * down +      \
                                      .06 * glide + .07 * trim +               \
                                      .22 * wallBack),                         \
                       -.15, 1.);                                              \
    /* Under the load of the power stroke the tips bend upward. */             \
    r.bow = armOpen * (.050 * flex + .016 * (load - 1.) +                      \
                       .040 * effort * down - .022 * tuck + .012 * trim);      \
    r.armFold = armStowTurn * r.stowed;                                        \
    r.handFold = handStowTurn * r.stowed;                                      \
    r.armRise = armOpen * (.105 + .085 * load +                                \
                           effort * (.66 * cos(phase + .30) + .06) +           \
                           .34 * brake + .38 * rigCatch() +                    \
                           .22 * side * steer + .11 * flex - .07 * sweep +     \
                           .03 * trim + .30 * wallBack);                       \
    r.armSweep = armOpen * (.95 * sweep +                                      \
                            effort * (.27 * cos(phase) + .15 * sin(2. * phase)) \
                            - .10 * glide + .08 * inner - .05 * brake +        \
                            .34 * wallBack);                                   \
    r.armTwist = armOpen * (effort * (.24 * rising - .22 * down) +             \
                            .16 * brake - .09 * side * steer - .05 * sweep +   \
                            .05 * trim - .28 * wallBack);                      \
    r.handSweep = handOpen * (.09 + .26 * glide + .98 * tuck -                 \
                              .10 * effort * down - .20 * snap + .49 * inner - \
                              .12 * outer + .26 * brake + .30 * sweep +        \
                              .09 * trim + .22 * wallBack) +                   \
                  1.5 * (armOpen - handOpen);                                  \
    /* The hand trails the arm: above it on the way down, hanging below it    \
       on the way up, and flicked up past it at the top. */                   \
    r.handBend =                                                               \
        handOpen * (effort * (.20 * sin(phase + .30) - .18 * tuck +            \
                              .26 * snap - .04) -                              \
                    .10 + .13 * load - .40 * inner + .15 * flex +              \
                    .20 * sweep + .10 * trim + .42 * wallBack);                \
    r.armLength = armSpan *                                                    \
                  mix(1., armStowSpan, smoothstep(0., 1., r.stowed)) *         \
                  (1. - armOpen * (.62 * sweep + .24 * tuck + .10 * wallBack));\
    r.armAxis = rigTurn(armRest, armStow, r.armFold);                          \
    r.wrist = wingShoulder + wingArmTurn(r, armRest) * r.armLength;            \
    r.lift = wingArmTurn(r, wingHandTurn(r, handNormal));                      \
    return r;                                                                  \
  }                                                                            \
  /* Rest a wing point on the flank while stowed and carry it with the trunk.  \
     p is in right-wing space. attach is 1 where membrane grows from the body. \
     Free folded fingers cantilever from the shoulder station rather than      \
     pinning to the pelvis, so the trailing tips float clear as the back bends.\
   */                                                                          \
  vec3 wingSettle(WingRig r, vec3 p, float side, float attach) {               \
    float wall = flankWidth(p.y, p.z) + side * rigCenterX + .004;              \
    float x = p.x + side * rigCenterX * r.stowed;                              \
    x = mix(x, max(x, wall), r.hug);                                           \
    vec3 q = vec3(x * side, p.y, p.z);                                         \
    vec3 pinned = spineStation(q, clamp(p.z, rigShoulderZ, rigHipZ), 1.);      \
    vec3 pivot = vec3(side * wingShoulder.x, wingShoulder.y, rigShoulderZ);    \
    vec3 pivotAt = spineStation(pivot, rigShoulderZ, 1.);                      \
    vec3 rel = q - pivot;                                                      \
    vec3 freePos = pivotAt + mix(rel, spineTurn(rel, rigShoulderZ, 1.),        \
                                 mix(1., .28, r.stowed));                      \
    return mix(freePos, pinned, attach);                                       \
  }                                                                            \
  /* Secondary motion varies continuously across the radial panel seams. */    \
  vec3 foldedWingMotion(float side, float finger, float v) {                   \
    float stride = clamp(uRunnerCurve.y, -1.5, 1.5) * v;                       \
    float archLift = max(stride, 0.) * .018 + abs(stride) * .005;              \
    float flare = clamp(uRunnerClimbTail.z, 0., 1.) * v *                      \
                  (1. + .22 * clamp(-side * uRunnerCurve.x, -1., 1.));         \
    float mantle = clamp(uRunnerLife.z, 0., 1.) * v;                           \
    float tipLag = smoothstep(1., 5., finger);                                 \
    return vec3(.0075 * abs(stride) + .0055 * max(stride, 0.) +                \
                flare * (.028 + .020 * v) +                                    \
                mantle * (.013 + .005 * sin(2. * uRunnerLife.y - 9. * v        \
                                            + 1.7 * finger)),                  \
                archLift + .008 * stride * tipLag +                            \
                flare * (.026 + .016 * v) + .008 * mantle,                     \
                -.005 * stride * tipLag -                                      \
                .014 * flare * smoothstep(2., 5., finger));                    \
  }                                                                            \
  /* Body-local digit II, including clearance and stowed mantle motion. */     \
  vec3 wingTipPoint(float side) {                                              \
    WingRig r = wingRig(side);                                                 \
    vec3 p = r.wrist + wingFinger(r, wingReach, 0., 0.) +                      \
             r.lift * (r.bow * tipSpan);                                       \
    float blend = smoothstep(.15, 1., r.stowed);                               \
    p = mix(p, foldTip + foldedWingMotion(side, 5., 1.), blend);               \
    p.x += .045 * sin(rigPi * blend);                                          \
    return wingSettle(r, p, side, 0.);                                         \
  }                                                                            \
  /* end of the shared rig core */
#define CLIFF_RUNNER_TEXT_(...) #__VA_ARGS__
#define CLIFF_RUNNER_TEXT(...) CLIFF_RUNNER_TEXT_(__VA_ARGS__)

inline constexpr char runnerPose[] = R"GLSL(
uniform vec3 uRunnerPos;
uniform vec3 uRunnerFrameR, uRunnerFrameU, uRunnerFrameF; // BodyFrame right, up, forward
uniform vec3 uRunnerWing;    // x phase, y effort, z spread
uniform vec3 uRunnerMuscle;  // x braking, y load, z wingTrim
uniform vec3 uRunnerSpring;  // x coil 0..1, y releaseTime, z lastCatch
uniform vec3 uRunnerSpine;   // x tailTurn, y climbPhase, z climbing
uniform vec3 uRunnerCurve;   // x lateral S-bend, y dorsal arch, z chest-pelvis twist
uniform vec3 uRunnerHead;    // x yaw, y pitch, z roll in radians
uniform vec3 uRunnerEars;    // x left, y right in -1..1, z slipstream layback
uniform vec3 uRunnerAero;    // x dive sweep, y aeroelastic flex, z stall buffet
uniform vec3 uRunnerLife;    // x coat shake 0..1, y its phase in radians, z wing mantle ruffle 0..1
uniform vec3 uRunnerTrim;    // x left wing tip trim, y right, -1..1
uniform vec3 uRunnerTail;    // x swish, y lift, z curl of the tip, -1..1
uniform vec4 uRunnerTailYaw;   // 4-station flexible whip-chain yaw (rad) at t = .25,.50,.75,1.0
uniform vec4 uRunnerTailPitch; // 4-station flexible whip-chain pitch (rad) at t = .25,.50,.75,1.0
uniform vec2 uRunnerTailRoll;  // x leaf-vane axial roll (rad), y wake flutter (0..1)
uniform vec4 uRunnerLoad;    // weight on each paw 0..1, FL FR HL HR
uniform vec4 uRunnerExpr;    // x blink, y exertion, z landSquash, w wallFoldBack
uniform vec4 uRunnerClimbTail; // x climbHang, y wallClearance, z balanceFlare, w skidAmount
uniform vec3 uLimbEnd[4];    // contact point under each sole, FL FR HL HR
uniform vec3 uLimbNorm[4];   // surface normal at that contact
)GLSL" CLIFF_RUNNER_TEXT(CLIFF_RUNNER_RIG_CORE) R"GLSL(
mat2 turn(float a) { return mat2(cos(a),sin(a),-sin(a),cos(a)); }
// Yaw, pitch and roll in the sense of BodyFrame::fromYawPitchBank.
vec3 turnHead(vec3 v, vec3 a) {
    v.xy=turn(-a.z)*v.xy;
    v.yz=turn(a.y)*v.yz;
    v.xz=turn(a.x)*v.xz;
    return v;
}

// Rest landmarks of the sculpt, matching RestRig in flight_state.hpp. The
// skin hangs on its own chain: point of the shoulder or hip, elbow or hock,
// wrist or ankle, and for the hind legs the stifle between hip and hock. The
// paw rides the contact under its sole.
const vec3 limbRoot[4]=vec3[4](vec3(-.034,.045,-.100),vec3(.034,.045,-.100),
                               vec3(-.040,.040,.130),vec3(.040,.040,.130));
const vec3 limbMid[4]=vec3[4](vec3(-.0369,-.0099,-.0681),vec3(.0369,-.0099,-.0681),
                              vec3(-.0385,-.0779,.1413),vec3(.0385,-.0779,.1413));
const vec3 limbKnee[2]=vec3[2](vec3(-.045,-.022,.078),vec3(.045,-.022,.078));
const vec3 limbWrist[4]=vec3[4](vec3(-.030,-.135,-.092),vec3(.030,-.135,-.092),
                                vec3(-.044,-.136,.122),vec3(.044,-.136,.122));
const vec3 limbEnd[4]=vec3[4](vec3(-.037,-.154,-.125),vec3(.037,-.154,-.125),
                              vec3(-.051,-.153,.098),vec3(.051,-.153,.098));
// Elbows point aft, in the plane of the sculpted foreleg.
const vec3 elbowPole[2]=vec3[2](vec3(-.14,.04,.99),vec3(.14,.04,.99));
const float pawSole=-.1605;

// Two bones solved from a root to an end: the joint between them, the axis
// it turns about, and how far each bone had to stretch or give.
struct LimbChain { vec3 mid,hinge; float upper,lower; };
LimbChain limbChain(vec3 root,vec3 end,float upper,float lower,vec3 pole) {
    LimbChain c;
    vec3 chain=end-root;
    float reach=max(length(chain),1e-5);
    chain/=reach;
    // Past full reach both bones lengthen together. Folded shorter than the
    // bones allow, the lower one gives.
    float stretch=max(1.,reach/(.999*(upper+lower)));
    float fold=clamp((upper*upper-lower*lower+reach*reach/(stretch*stretch))
                     *stretch/(2.*upper*reach),-1.,1.);
    vec3 bend=pole-chain*dot(pole,chain);
    // A limb laid along its pole turns its joint out in the pole's vertical half-space.
    vec3 other=vec3(pole.x,pole.y<0.?-.9:.9,0.);
    other-=chain*dot(other,chain);
    bend=normalize(mix(other,bend,smoothstep(.02,.20,dot(bend,bend)/dot(pole,pole)))
                   +vec3(3e-9,9e-9,3e-9));
    c.hinge=cross(bend,chain);
    c.mid=root+(chain*fold+bend*sqrt(1.-fold*fold))*(upper*stretch);
    c.upper=stretch;
    c.lower=length(end-c.mid)/lower;
    return c;
}
// Carry an offset from a bone at rest to the same bone posed. Each bone is
// its hinge, its own direction and the square to both.
vec3 limbCarry(vec3 q,vec3 hinge0,vec3 along0,vec3 hinge1,vec3 along1,float give) {
    return hinge1*dot(q,hinge0)+along1*(dot(q,along0)*give)
          +cross(hinge1,along1)*dot(q,cross(hinge0,along0));
}
// The paw as it stands on its contact: across, up and toe axes.
mat3 pawFrame(vec3 up) {
    up=dot(up,up)>1e-8?normalize(up):vec3(0.,1.,0.);
    vec3 toe=vec3(0.,up.z,-1.);
    toe-=up*dot(toe,up);
    toe=dot(toe,toe)>1e-6?normalize(toe):normalize(cross(up,vec3(1.,0.,0.)));
    return mat3(cross(toe,up),up,-toe);
}
void poseLimb(int id,float along,inout vec3 p,inout vec3 n,inout vec3 g) {
    bool hind=id>=2;
    vec3 r0=limbRoot[id],m0=limbMid[id],w0=limbWrist[id];
    vec3 knee0=limbKnee[hind?id-2:0];
    vec3 sole=vec3(limbEnd[id].x,pawSole,limbEnd[id].z);
    vec3 c1=uLimbEnd[id],up=uLimbNorm[id];
    if(dot(c1,c1)+dot(up,up)<1e-8) { c1=sole; up=vec3(0.,1.,0.); }
    mat3 paw=pawFrame(up);
    vec3 w1=c1+paw*(w0-sole);
    float climbSplay=clamp(uRunnerClimbTail.y,0.,1.);
    // A paw that carries nothing hangs from its wrist, toes down. Fade droop
    // out for aft-streamlined flight hindpaws (up.y <= 0) and keep climbing
    // swing paws feline and bark-ready instead of hanging floppy off the wall.
    float droop=(1.-clamp(uRunnerLoad[id],0.,1.))*(hind?.42:.62)
               *smoothstep(-.25,.45,up.y)*(1.-.65*climbSplay);
    if(droop>1e-3) {
        float c=cos(droop),sn=sin(droop);
        vec3 toe=-paw[2],lift=paw[1];
        paw[1]=lift*c+toe*sn;
        paw[2]=-(toe*c-lift*sn);
        c1=w1-paw*(w0-sole);
    }
    float limbSide=(id==0||id==2)?-1.:1.;
    // Anchor the limb socket on spineStation() at its girdle so S-bend turns,
    // dorsal arches, landing squash, braking crouch, and coat shakes carry the
    // shoulder and hip roots coherently with the torso (zero socket shear).
    vec3 rGirdle=spineStation(r0,r0.z,1.);
    // The shoulder blade swings after the paw as a cat's does; the hip less.
    vec3 slide=w1-w0;
    slide.x*=mix(.3,.52,climbSplay);
    slide*=hind?.10:.40;
    float maxSlide=hind?.014:mix(.034,.042,climbSplay);
    vec3 r1=rGirdle+slide*min(1.,maxSlide/max(length(slide),1e-5));
    // A foreleg is upper arm and forearm. In a hind leg thigh and foot bone
    // keep to one another's line as the stifle and hock fold together, so
    // the two turn as one bone about the shank between them.
    vec3 first=hind?(knee0-r0)+(w0-m0):m0-r0;
    vec3 second=hind?m0-knee0:w0-m0;
    float upper=length(first),lower=length(second);
    vec3 chain0=normalize(w0-r0);
    vec3 pole=normalize(hind?first-chain0*dot(first,chain0):elbowPole[id]);
    vec3 poleSpin=spineTurn(pole,r0.z,1.);
    vec3 pole1=normalize(mix(pole,dot(poleSpin,poleSpin)>1e-8?normalize(poleSpin):pole,
                             hind?.38:.48));
    // Splay elbows and knees wide outward while climbing so the limbs hug and
    // embrace vertical rock/bark instead of tucking straight underneath.
    if(climbSplay>1e-4) {
        vec3 climbPole=hind?normalize(vec3(limbSide*.82,.15,-.55))
                           :normalize(vec3(limbSide*.88,.24,.42));
        pole1=normalize(mix(pole1,climbPole,(hind?.65:.72)*climbSplay));
    }
    // No limb folds flat. A paw drawn in closer than its bones allow hangs
    // that much lower.
    float least=abs(upper-lower)+.014;
    vec3 tucked=w1-r1;
    float span=max(length(tucked),1e-5);
    if(span<least) {
        vec3 drop=tucked*((least-span)/span);
        w1+=drop;
        c1+=drop;
    }
    // A paw set down beyond the limb's reach rises on its toes, heel first,
    // as a dog's does at the end of a stride, before any bone has to stretch.
    float most=.985*(upper+lower);
    if(dot(w1-r1,w1-r1)>most*most) {
        vec3 toes=sole+vec3(0.,0.,-.022);
        vec3 pivot=c1+paw*(toes-sole);
        float heel=length(w0-toes);
        vec3 axis=pivot-r1;
        float far=max(length(axis),1e-5);
        axis/=far;
        float run=clamp((far*far+most*most-heel*heel)/(2.*far),far-heel,most);
        vec3 side=(w1-r1)-axis*dot(w1-r1,axis);
        side=dot(side,side)>1e-10?normalize(side):vec3(0.,1.,0.);
        vec3 lifted=r1+axis*run+side*sqrt(max(most*most-run*run,0.));
        // Hold the heel's length from the toes even where the limb must stretch.
        lifted=pivot+normalize(lifted-pivot)*heel;
        vec3 from=normalize(w1-pivot),to=normalize(lifted-pivot);
        vec3 turnAxis=cross(from,to);
        float sine=length(turnAxis),cosine=dot(from,to);
        if(sine>1e-5) {
            turnAxis/=sine;
            for(int i=0;i<3;++i)
                paw[i]=paw[i]*cosine+cross(turnAxis,paw[i])*sine
                      +turnAxis*(dot(turnAxis,paw[i])*(1.-cosine));
        }
        c1=pivot-paw*(toes-sole);
        w1=c1+paw*(w0-sole);
    }
    vec3 pawP=c1+paw*(p-sole),pawN=paw*n,pawG=paw*g;
    if(along>=.95) { p=pawP; n=pawN; g=pawG; return; }
    // When a hindleg trails aft in flight, its rest stifle pole (-Z) becomes
    // nearly anti-parallel to (w1 - r1). Smoothly swing the stifle pole
    // ventrally and slightly outward so the 3-bone pantograph stays silky-smooth
    // with zero knee-flip from slow glide through high-speed dive and flare.
    if(hind) {
        vec3 aimDir=w1-r1;
        float aimLen=max(length(aimDir),1e-5);
        float aft=smoothstep(.15,.75,aimDir.z/aimLen)*(1.-climbSplay);
        if(aft>1e-4) {
            vec3 aftPole=normalize(vec3((id==2?-1.:1.)*.22,-.92,-.32));
            pole1=normalize(mix(pole1,aftPole,aft));
        }
    }
    LimbChain rest=limbChain(r0,w0,upper,lower,pole);
    LimbChain posed=limbChain(r1,w1,upper,lower,pole1);
    vec3 a0=normalize(rest.mid-r0),b0=normalize(w0-rest.mid);
    vec3 a1=normalize(posed.mid-r1),b1=normalize(w1-posed.mid);
    // Either side of a joint a point follows its own bone, and across the
    // joint the two bones turn into one another.
    vec3 joint0,joint1,along0,along1;
    float give;
    if(hind) {
        vec3 knee1=r1+limbCarry(knee0-r0,rest.hinge,a0,posed.hinge,a1,posed.upper);
        vec3 hock1=knee1+limbCarry(m0-knee0,rest.hinge,b0,posed.hinge,b1,posed.lower);
        vec3 shank=normalize(m0-knee0);
        float below=smoothstep(-.014,.014,dot(p-m0,normalize(shank+normalize(w0-m0))));
        float k=below>0.?1.-below
                        :smoothstep(-.024,.024,dot(p-knee0,normalize(normalize(knee0-r0)+shank)));
        joint0=below>0.?m0:knee0;
        joint1=below>0.?hock1:knee1;
        along0=normalize(mix(a0,b0,k));
        along1=normalize(mix(a1,b1,k));
        give=mix(posed.upper,posed.lower,k);
    } else {
        float k=smoothstep(.40,.60,along);
        joint0=rest.mid;
        joint1=posed.mid;
        along0=normalize(mix(a0,b0,k));
        along1=normalize(mix(a1,b1,k));
        give=dot(p-joint0,along0)<0.?posed.upper:posed.lower;
    }
    vec3 limbP=joint1+limbCarry(p-joint0,rest.hinge,along0,posed.hinge,along1,give);
    vec3 limbN=limbCarry(n,rest.hinge,along0,posed.hinge,along1,1.);
    vec3 limbG=limbCarry(g,rest.hinge,along0,posed.hinge,along1,1.);
    // The cuff of skin over the wrist turns with the paw.
    float wrist=smoothstep(.88,.95,along);
    p=mix(limbP,pawP,wrist);
    n=mix(limbN,pawN,wrist);
    g=mix(limbG,pawG,wrist);
}

// Pinnae swivel on the skull: hand is -1 left, +1 right, reach runs base to tip.
void poseEar(inout vec3 p,inout vec3 n,inout vec3 g,float hand,float reach) {
    vec3 base=vec3(hand*.0410,.2294,-.1618);
    float lay=clamp(uRunnerEars.z,0.,1.);
    float brake=clamp(uRunnerMuscle.x,0.,1.);
    float alert=clamp((hand<0.?uRunnerEars.x:uRunnerEars.y)+.55*brake*(1.-lay),-1.,1.);
    float prick=max(alert,0.),turned=max(-alert,0.);
    float hinge=smoothstep(.02,.36,reach);
    float idle=1.-clamp(uRunnerWing.z,0.,1.);
    float flick=.05*idle*pow(.5+.5*sin(.83*uTime+2.4*hand+sin(.31*uTime)),12.);
    float stream=lay*reach*reach*(.16+.04*sin(31.*uTime+hand*1.9-5.*reach)
                                 +.025*sin(47.*uTime+hand*.7));
    // In a shake the pinnae flop from side to side behind the skull, the
    // tips last.
    float shake=clamp(uRunnerLife.x,0.,1.);
    float flop=shake*sin(uRunnerLife.y+.9-2.6*reach)*(.25+.75*reach);
    // Keep cup/rise/splay within anatomical pinna limits so hollow thin ear
    // cones never wring or fold through themselves during steep climbs.
    float rise=hinge*(.32*prick-.16*turned-.28*lay+flick-.24*shake)-stream;
    float splay=hinge*(.26*turned-.08*prick+.10*lay+.40*hand*flop);
    float cup=hinge*(.18*prick-.15*turned);
    vec3 axis=normalize(vec3(hand*.08,.50,.86));
    p-=base;
    p=rigTurn(p,axis,hand*cup); n=rigTurn(n,axis,hand*cup); g=rigTurn(g,axis,hand*cup);
    p.yz=turn(-rise)*p.yz; n.yz=turn(-rise)*n.yz; g.yz=turn(-rise)*g.yz;
    p.xz=turn(-hand*splay)*p.xz; n.xz=turn(-hand*splay)*n.xz; g.xz=turn(-hand*splay)*g.xz;
    p+=base;
}

// Continuous blended-harmonic breathing: calm base breath (~1.07 Hz) plus brisk
// 2x exertion harmonic (~2.14 Hz) so changing exertion never causes phase jumps.
float runnerBreath(float exert, out float flankLag) {
    float e=clamp(exert,0.,1.);
    float basePhase=(1.07*uTime+.05*sin(.31*uTime))*6.2832;
    float fastPhase=(2.14*uTime+.07*sin(.53*uTime))*6.2832;
    float calmWave=sin(basePhase+.9*sin(basePhase));
    float fastWave=sin(fastPhase+.65*sin(fastPhase));
    float blend=smoothstep(0.,1.,e);
    float depth=mix(1.,2.1,e);
    flankLag=depth*mix(sin(basePhase-.9),.42*sin(basePhase-.9)+.72*sin(fastPhase-.75),blend);
    return depth*mix(calmWave,.42*calmWave+.72*fastWave,blend);
}

void poseBody(inout vec3 p,inout vec3 n,inout vec3 g,int material) {
    vec3 rest=p;
    int part=int(floor(texcoord.x+1e-4));
    float share=clamp((texcoord.x-float(part))/.99,0.,1.);
    float along=texcoord.y;
    if(part==5) {
        if(material==71) poseEar(p,n,g,rest.x<0.?-1.:1.,share);
        // Subtle upper-eyelid tuck during procedural blink (eyes only; nose untouched).
        float blink=clamp(uRunnerExpr.x,0.,1.);
        if(blink>.001 && rest.y>.14 && rest.z>-.245) {
            if(material==73 && abs(rest.x)>.018) {
                float upperEye=smoothstep(.183,.194,rest.y);
                p.y-=blink*.0024*upperEye;
                p.x+=sign(rest.x)*blink*.0006*upperEye;
            } else if(material==70 && rest.y>.184 && rest.y<.206 && rest.z>-.234 && rest.z<-.202) {
                float dx=(abs(rest.x)-.031)/.008;
                float dy=(rest.y-.195)/.007;
                float dz=(rest.z+.218)/.012;
                p.y-=blink*.0018*exp(-(dx*dx+dy*dy+dz*dz));
            }
        }
        float neck=smoothstep(0.,.8,along),skull=smoothstep(.45,1.,along);
        float idle=1.-smoothstep(0.,.5,uRunnerWing.z);
        // The head is never quite still: it rides the breath and drifts.
        vec3 look=uRunnerHead+idle*vec3(.025*sin(.9*uTime+1.3*sin(.37*uTime)),
                                        .018*sin(1.07*uTime+.6),0.);
        look=clamp(look,vec3(-1.4,-.9,-.9),vec3(1.4,.9,.9));
        // Athletic gallop neck carriage & stride pump: extension stretches the
        // neck forward and low; gather draws it subtly back toward the withers.
        // While climbing, lower the neck close to the rock face and crane the
        // skull upward toward the next handhold.
        float climbCrane=clamp(uRunnerClimbTail.y,0.,1.);
        float strideCurve=clamp(uRunnerCurve.y,-1.5,1.5);
        float exert=clamp(uRunnerExpr.y,0.,1.)*idle;
        float reachPump=-strideCurve;
        const vec3 atlas=vec3(0.,.165,-.185),neckBase=vec3(0.,.085,-.125);
        vec3 skullLook=vec3(look.x*.62,look.y*mix(.62,.95,climbCrane),look.z*.62)*skull;
        vec3 neckLook=vec3(look.x*.38,
                           look.y*(.38*(1.-climbCrane))-.36*climbCrane,
                           look.z*.38)*neck;
        p=atlas+turnHead(p-atlas,skullLook); n=turnHead(n,skullLook); g=turnHead(g,skullLook);
        p=neckBase+turnHead(p-neckBase,neckLook); n=turnHead(n,neckLook); g=turnHead(g,neckLook);
        p.z-=neck*(.015*reachPump+.010*exert+.022*climbCrane);
        p.y-=neck*(.016*max(reachPump,0.)+.011*exert-.005*max(-reachPump,0.)+.028*climbCrane);
        float ride=1.-.45*skull;
        p=spineStation(p,rest.z,ride);
        n=normalize(spineTurn(n,rest.z,ride));
        g=normalize(spineTurn(g,rest.z,ride));
        return;
    }
    // Ribs widen and lift with each breath and the flanks follow a moment
    // later, less when the wings are working. Exertion deepens and quickens it.
    float flankLag=0.;
    float breathAmp=1.-.6*clamp(uRunnerWing.z,0.,1.);
    float breath=runnerBreath(uRunnerExpr.y,flankLag)*breathAmp;
    float ribs=smoothstep(-.13,-.05,rest.z)*(1.-smoothstep(.02,.11,rest.z))
              *smoothstep(-.035,.050,rest.y);
    float flank=smoothstep(.0,.05,rest.z)*(1.-smoothstep(.07,.13,rest.z))
               *smoothstep(-.02,.03,rest.y)*(1.-smoothstep(.07,.12,rest.y));
    vec3 trunk=rest;
    trunk.x+=(rest.x-rigCenterX)*(.034*breath*ribs+.020*flankLag*breathAmp*flank);
    trunk.y+=(rest.y-.03)*.018*breath*ribs;
    // The withers rise and settle with it.
    float withers=exp(-dot(rest.yz-vec2(.125,-.075),rest.yz-vec2(.125,-.075))/.0030);
    trunk.y+=.0022*breath*withers;
    // Shoulder blades: each stands up under the skin as its leg takes the
    // weight and sinks as the leg swings, and both rise in a crouch. This
    // is the roll of a stalking cat's shoulders.
    for(int i=0;i<2;++i) {
        vec3 blade=rest-vec3(i==0?-.030:.030,.118,-.080);
        float load=clamp(uRunnerLoad[i],0.,1.);
        float crouch=dot(uLimbNorm[i],uLimbNorm[i])>1e-8?max(0.,uLimbEnd[i].y-pawSole):0.;
        trunk.y+=exp(-dot(blade*vec3(1.,.8,.75),blade*vec3(1.,.8,.75))/.00095)
                *min(.006*(load-.5)+.32*crouch*load,.018);
    }
    // Loose skin lags the shake and ripples over the ribs.
    trunk.x+=.004*clamp(uRunnerLife.x,0.,1.)*sin(2.*uRunnerLife.y-38.*rest.z+17.*rest.y);
    trunk=spineStation(trunk,rest.z,1.);
    vec3 trunkN=spineTurn(n,rest.z,1.);
    vec3 trunkG=spineTurn(g,rest.z,1.);
    if(part>=1) {
        poseLimb(part-1,along,p,n,g);
        p=mix(trunk,p,share);
        n=normalize(mix(trunkN,n,share));
        g=normalize(mix(trunkG,g,share));
    } else {
        p=trunk;
        n=normalize(trunkN);
        g=normalize(trunkG);
    }
}

// Wing membrane from the scapula and the flank at the hip out to the finger
// tips, the same points as WING_RIM in scripts/build_runner_wings.py.
const vec3 wingRim[8]=vec3[8](wingShoulder,vec3(.042,.061,.128),
                              vec3(.292,.056,.302),vec3(.565,.032,.305),
                              vec3(.794,.007,.282),wingTipRest,
                              vec3(.767,.055,-.006),vec3(.552,.123,-.091));
const float wingScallop=.142;
// Signed angles from digit II in the hand plane (WING_FAN in the baker).
const float wingFan[8]=float[8](2.45408042,1.92122391,1.23267217,.65926137,
                                  .30405057,0.,-.14260432,-.25112408);
const vec3 foldWrist=vec3(.048,.146,-.036);
const vec3 foldElbow=vec3(.049,.119,-.060);
const vec3 foldRim[8]=vec3[8](wingShoulder,vec3(.052,.078,.076),
                              vec3(.062,.050,.156),vec3(.055,.080,.178),
                              vec3(.047,.104,.194),foldTip,
                              vec3(.044,.138,.124),vec3(.046,.147,.048));
vec3 wingFoldedPoint(int panel,float u,float v,float side) {
    float finger=float(panel)+u;
    float web=panel>=1&&panel<=4?sin(rigPi*u):0.;
    vec3 rim=mix(foldRim[panel],foldRim[panel+1],u);
    rim.z-=.029*web;
    vec3 p=mix(foldWrist,rim,v);
    // The leading digit forms the ridge. Each sheet sinks slightly between
    // its two tendons, then turns out again at the next finger.
    float bow=sin(rigPi*v);
    p.x+=(.004*bow-.0045*web*v);
    p.y+=.006*bow;
    if(panel==0) {
        // Smooth organic elbow arch tucked flush into the furred shoulder blade
        // (no sharp V-cusp hook protruding off the flank).
        float bend=sin(rigPi*v);
        p+=(foldElbow-.5*(foldWrist+wingShoulder))*bend*pow(1.-u,2.);
    }
    float lag=0.;
    float breath=runnerBreath(uRunnerExpr.y,lag)*bow;
    float freeMask=smoothstep(0.,1.,finger);
    p+=(vec3(.0036,.0042,0.)*breath+foldedWingMotion(side,finger,v))*freeMask;
    return p;
}
vec3 wingPoint(WingRig r,float side,float f,float v) {
    int panel=int(clamp(floor(f),0.,6.));
    float u=clamp((f-float(panel)-.002)/.996,0.,1.);
    float fc=float(panel)+u;
    float web=(panel>=1&&panel<=4)?sin(rigPi*u):0.;
    vec3 rim=mix(wingRim[panel],wingRim[panel+1],u);
    rim.xz-=normalize(rim.xz-wingWrist.xz)*(wingScallop*web);
    vec3 edge=r.wrist+wingFinger(r,rim-wingWrist,mix(wingFan[panel],wingFan[panel+1],u),
                                 .032*clamp(5.-fc,0.,3.));
    float attach=panel==0?1.:(panel==1?1.-smoothstep(0.,1.,u):0.);
    edge=mix(edge,panel==0?rim:wingRim[1],attach);
    vec3 p=mix(r.wrist,edge,v);
    float open=1.-r.stowed;
    vec3 lift=normalize(mix(r.lift,wingArmTurn(r,vec3(0.,1.,0.)),attach));
    float skin=sin(rigPi*u)*v;
    float effort=clamp(uRunnerWing.y,0.,1.5),load=clamp(uRunnerMuscle.y,0.,2.5);
    // The membrane cups deeper while it drives air down and goes slack on
    // the way back up.
    float cup=1.+effort*(.65*max(0.,sin(uRunnerWing.x))-.35*max(0.,-sin(uRunnerWing.x)));
    float camber=(.018*sin(rigPi*v)+.012*skin*(panel<=4?1.:.25))*cup*mix(.2,1.,1.-clamp(r.fanClose,0.,1.));
    float buffet=clamp(uRunnerAero.z,0.,1.);
    float billow=.016*(load-1.)+.026*clamp(uRunnerMuscle.x,0.,1.)
                +.036*effort*sin(uRunnerWing.x-.9-.25*fc)
                +.013*sin(3.8*uTime+side*.8+1.7*fc)
                +.008*sin(7.1*uTime+side*1.7-2.3*fc)
                +buffet*v*(.020*sin(34.*uTime-5.5*fc+side)
                          +.012*sin(57.*uTime+3.1*fc));
    p+=lift*(camber+r.bow*v*v*length(rim-wingWrist)+open*skin*billow);
    if(panel==0) {
        vec3 arm=r.wrist-wingShoulder;
        float span=length(arm);
        vec3 axis=arm/max(span,1e-4);
        vec3 aft=vec3(0.,-.2,1.)-axis*dot(vec3(0.,-.2,1.),axis);
        float straight=min(span/armSpan,1.);
        vec3 upper=normalize(mix(axis*straight+aft/max(length(aft),1e-3)*sqrt(max(0.,1.-straight*straight)),
                                 vec3(.10,-.22,.97),smoothstep(0.,1.,r.stowed)));
        vec3 elbow=wingShoulder+upper*(.5*armSpan)
                  +wingArmTurn(r,vec3(0.,-.012,.037))*straight;
        vec3 bone=v<.5?mix(r.wrist,elbow,2.*v):mix(elbow,wingShoulder,2.*v-1.);
        p+=(bone-mix(r.wrist,wingShoulder,v))*(1.-u)*(1.-u);
    }
    // Lift the free hand clear while the scapular end stays seated.
    float foldBlend=smoothstep(.15,1.,r.stowed);
    if(foldBlend>0.) {
        vec3 folded=wingFoldedPoint(panel,u,v,side);
        p=mix(p,folded,foldBlend);
        p.x+=.045*sin(rigPi*foldBlend)*v*(1.-attach);
    }
    vec3 settled=wingSettle(r,p,side,attach*v);
    // The flank clearance applies to cloth and free fingers. Ease the arm
    // back into the sculpt over its last few centimetres.
    float socket=attach*smoothstep(.74,1.,v);
    if(socket<=0.) return settled;
    return mix(settled,spineStation(vec3(side*p.x,p.y,p.z),
               mix(rigShoulderZ,clamp(p.z,rigShoulderZ,rigHipZ),attach*v),1.),socket);
}
void poseWing(inout vec3 p,inout vec3 n,vec4 boneData) {
    float side=p.x<0.?-1.:1.;
    float f=texcoord.x,v=texcoord.y,panel=floor(f);
    WingRig r=wingRig(side);
    vec3 surfP=wingPoint(r,side,f,v);
    if(boneData.x>1.5) {
        // The hook follows the carpus. Billowing membrane normals near the
        // collapsed fan apex are a poor frame for a rigid thumb.
        float fold=smoothstep(.15,1.,r.stowed);
        vec3 fore=normalize(mix(-wingArmTurn(r,wingHandTurn(r,handChord)),vec3(.1,.68,-.73),fold));
        vec3 top=mix(r.lift,vec3(.1,.73,.68),fold);
        top=normalize(top-fore*dot(top,fore));
        vec3 axis=cross(fore,top);
        vec3 offset=(fore*boneData.y+axis*boneData.z+top*boneData.w)*mix(1.,.24,fold);
        float angle=fract(boneData.x)*(2.*rigPi);
        n=axis*cos(angle)+top*sin(angle);
        n.x*=side; offset.x*=side;
        p=surfP+spineTurn(offset,rigShoulderZ,1.);
        n=normalize(spineTurn(n,rigShoulderZ,1.));
        return;
    }
    float f0=max(f-.03,panel+.002),f1=min(f+.03,panel+.998),vn=max(v,.08);
    vec3 across=wingPoint(r,side,f1,vn)-wingPoint(r,side,f0,vn);
    vec3 outward=wingPoint(r,side,f,min(v+.03,1.))-wingPoint(r,side,f,max(v-.03,0.));
    vec3 surfN=cross(outward,across);
    surfN=dot(surfN,surfN)>1e-14?side*normalize(surfN):vec3(side*r.lift.x,r.lift.y,r.lift.z);
    if(boneData.x>.5) {
        // Sculpted 3D wing arm, wrist, thumb claw & finger bones deform welded to membrane!
        vec3 tv=dot(outward,outward)>1e-12?normalize(outward):vec3(side,0.,0.);
        vec3 tu=cross(tv,surfN);
        tu=dot(tu,tu)>1e-12?side*normalize(tu):vec3(0.,0.,1.);
        float foldedScale=panel==0.?mix(.66,.46,smoothstep(.35,1.,v)):.54;
        float bScale=mix(1.,foldedScale,smoothstep(.15,1.,r.stowed));
        vec3 off=boneData.yzw*bScale;
        p=surfP+tu*off.x+tv*off.y+surfN*off.z;
        vec3 bn=tu*boneData.y+surfN*boneData.w;
        n=dot(bn,bn)>1e-12?normalize(bn):surfN;
    } else {
        p=surfP;
        n=surfN;
    }
}

// The sculpted leaf-vaned tail as scripts/cook_tripo_runner.py reshapes it,
// rooted at z = 0.160 and 0.3158 m long (rig::tailRootZ, rig::tailLen). The
// centreline integrates a 4-station Catmull-Rom whip chain by angle so the
// shaft and leaf vane whip, S-curve, and roll cleanly without stretching.
const float tailRoot=.160,tailLength=.3158;
float tailRestY(float t) { return .107+.008*t+.014*t*t; }
float tailRestPitch(float t) { return atan(.008+.028*t,tailLength); }
float tailCatmull(float p0,float p1,float p2,float p3,float f) {
    float f2=f*f,f3=f2*f;
    return .5*((2.*p1)+(-p0+p2)*f+(2.*p0-5.*p1+4.*p2-p3)*f2+(-p0+3.*p1-3.*p2+p3)*f3);
}
float tailSpline(vec4 c,float t) {
    float u=clamp(t,0.,1.)*4.;
    if(u<1.) return tailCatmull(-c.x,0.,c.x,c.y,u);
    if(u<2.) return tailCatmull(0.,c.x,c.y,c.z,u-1.);
    if(u<3.) return tailCatmull(c.x,c.y,c.z,c.w,u-2.);
    return tailCatmull(c.y,c.z,c.w,2.*c.w-c.z,u-3.);
}
// x yaw toward +X, y pitch upward, z axial leaf-vane roll, at station t.
vec3 tailBend(float t) {
    float climb=clamp(uRunnerSpine.z,0.,1.);
    float climbHang=clamp(uRunnerClimbTail.x,0.,1.);
    float wallClear=clamp(uRunnerClimbTail.y,0.,1.);
    float clear=max(wallClear,.45*climb);
    float hang=max(climbHang,.35*climb);
    float whip=t*(.45+.55*t);
    float tip=t*t*t;
    float shake=clamp(uRunnerLife.x,0.,1.);
    float flutterAmt=clamp(uRunnerTailRoll.y,0.,1.)*smoothstep(.35,1.,t);
    float hasChain=step(1e-6,dot(uRunnerTailYaw,uRunnerTailYaw)+dot(uRunnerTailPitch,uRunnerTailPitch));

    float yaw=0.,pitch=0.,roll=0.;
    if(hasChain>.5) {
        yaw=tailSpline(uRunnerTailYaw,t)
           +.58*shake*whip*sin(uRunnerLife.y-5.4-3.8*t)
           +.08*flutterAmt*sin(19.5*uTime-8.5*t+1.1);
        // Keep wall clearance positive on steep climbs so the vane never clips rock.
        float outwardLift=(.18*clear+.06*hang)*smoothstep(0.,.70,t)+.10*clear*tip;
        pitch=tailSpline(uRunnerTailPitch,t)
             +outwardLift
             +.09*flutterAmt*sin(24.0*uTime-9.5*t);
        pitch=max(pitch,mix(-1.2,.12*clear,smoothstep(.05,.40,clear)));
        roll=uRunnerTailRoll.x*smoothstep(.08,.92,t)
            +.42*shake*whip*cos(uRunnerLife.y-5.4-3.8*t)
            +.20*flutterAmt*sin(22.0*uTime-7.5*t);
    } else {
        float phase=uRunnerWing.x,effort=clamp(uRunnerWing.y,0.,1.5);
        float spread=clamp(uRunnerWing.z,0.,1.);
        float brake=clamp(uRunnerMuscle.x,0.,1.);
        float dive=clamp(uRunnerAero.x,0.,1.);
        float skid=clamp(uRunnerClimbTail.w,0.,1.);
        float calm=1.-.8*dive;
        vec3 will=clamp(uRunnerTail,vec3(-1.5),vec3(1.5));
        yaw=-1.4*uRunnerSpine.x*whip*(1.-.35*t*t)
           +.95*will.x*whip+1.55*will.z*tip
           +calm*whip*(.10*sin(2.8*uTime-2.5*t)
                      +.12*(1.-spread)*sin(1.3*uTime-2.*t)
                      +.20*effort*sin(phase-3.2*t))
           +.55*shake*whip*sin(uRunnerLife.y-5.4-3.5*t);
        float outwardLift=(.28*clear+.10*hang)*smoothstep(0.,.75,t)+.15*clear*tip;
        pitch=whip*(.18*spread+.55*brake-.45*rigRelease()+.60*rigCatch()
                   +.62*will.y+.22*skid
                   +calm*(.35*effort*sin(phase-2.8*t)
                         +.05*(1.-spread)*sin(1.07*6.2832*uTime-1.5*t)))
             +outwardLift+.50*abs(will.z)*tip
             +dive*.75*(.02-tailRestPitch(t));
        pitch=max(pitch,mix(-1.2,.12*clear,smoothstep(.05,.40,clear)));
        roll=.35*will.x*smoothstep(.15,.95,t);
    }
    return vec3(yaw,pitch,roll);
}
void poseTail(inout vec3 p,inout vec3 n,inout vec3 g) {
    float t=clamp(texcoord.y,0.,1.);
    vec3 ring=vec3(p.x,p.y-tailRestY(t),0.);
    vec3 line=vec3(0.,tailRestY(t),tailRoot+tailLength*t);
    for(int i=0;i<12;++i) {
        float s=t*(float(i)+.5)/12.;
        vec3 bend=tailBend(s);
        float rest=tailRestPitch(s),pitch=rest+bend.y;
        float pace=tailLength/cos(rest)*t/12.;
        line+=pace*(vec3(sin(bend.x)*cos(pitch),sin(pitch),cos(bend.x)*cos(pitch))
                   -vec3(0.,sin(rest),cos(rest)));
    }
    vec3 bend=tailBend(t);
    ring.xy=turn(bend.z)*ring.xy; n.xy=turn(bend.z)*n.xy; g.xy=turn(bend.z)*g.xy;
    ring.yz=turn(-bend.y)*ring.yz; n.yz=turn(-bend.y)*n.yz; g.yz=turn(-bend.y)*g.yz;
    ring.xz=turn(-bend.x)*ring.xz; n.xz=turn(-bend.x)*n.xz; g.xz=turn(-bend.x)*g.xz;
    p=spineStation(line+ring,tailRoot,1.);
    n=normalize(spineTurn(n,tailRoot,1.));
    g=normalize(spineTurn(g,tailRoot,1.));
}

void poseRunner(inout vec3 p,inout vec3 n,inout vec3 g,int material,vec4 boneData) {
    if(material==72) poseWing(p,n,boneData);
    else if(material==74) poseTail(p,n,g);
    else poseBody(p,n,g,material);
    vec3 right=uRunnerFrameR,up=uRunnerFrameU,forward=uRunnerFrameF;
    if(dot(right,right)+dot(up,up)+dot(forward,forward)<.5) {
        right=vec3(1.,0.,0.); up=vec3(0.,1.,0.); forward=vec3(0.,0.,-1.);
    }
    p=uRunnerPos+right*p.x+up*p.y-forward*p.z;
    n=normalize(right*n.x+up*n.y-forward*n.z);
    g=normalize(right*g.x+up*g.y-forward*g.z);
}
void poseRunner(inout vec3 p,inout vec3 n,inout vec3 g,int material) {
    poseRunner(p,n,g,material,vec4(0.));
}
)GLSL";
inline constexpr char runnerMaterial[] = R"GLSL(
uniform vec3 uRunnerWing;
uniform vec4 uRunnerExpr;
uniform vec2 uRunnerNight; // x nightAdapt (0..1), y echoPing (0..1)
uniform sampler2DArray runnerPack;
uniform float uHasRunnerTex;
uniform float uHasWingTex;
void runnerSurface(int part,vec3 p,vec2 st,vec2 mUV,inout vec3 n,vec3 view,
                   out vec3 tex,out float rough,out float transmit,out vec3 transmitCol) {
    float coarse=duffGrain(p.xz*vec2(103.,37.)+p.y*31.);
    float grain=duffGrain(p.xz*vec2(810.,175.)+p.y*183.);
    rough=.78;
    transmit=0.;
    transmitCol=vec3(0.);
    if(part==72) {
        if(dot(n,view)<0.) n=-n;
        float across=fract(st.x),reach=st.y;
        float seam=min(across,1.-across);
        float thin=smoothstep(.10,.88,reach)*smoothstep(.04,.38,seam);
        float leading=smoothstep(4.85,5.35,st.x);
        float stripe=abs(p.x)+.65*p.z+.75*p.z*p.z;
        float bandWidth=.034+.009*cos(13.*p.z);
        float outerBand=1.-smoothstep(bandWidth-.002,bandWidth+.002,abs(stripe-.735));
        float taut=smoothstep(.12,.85,uRunnerWing.z);
        if(uHasWingTex>.5) {
            // 2048x2048 wing maps in runnerPack layers 2 and 3: colour with
            // how much light the skin stops in alpha, and the normal with
            // roughness in alpha (scripts/build_runner_wings.py).
            vec4 albStop=texture(runnerPack,vec3(mUV,2.));
            vec4 normRough=texture(runnerPack,vec3(mUV,3.));
            tex=albStop.rgb;
            vec3 nSample=normRough.rgb*2.-1.;
            nSample.xy*=.85;
            nSample=normalize(nSample);
            n=registeredNormal(mUV,n,nSample);
            // Skin, never lacquer: matt and leathery over its whole range.
            rough=clamp(normRough.a,.46,.89);
            // The sun comes through the clear membrane between the bones
            // and veins, most where the wing is drawn taut.
            transmit=(1.-albStop.a)*mix(.27,1.,taut);
            transmitCol=mix(vec3(1.16,.77,.49),vec3(.91,.48,.28),albStop.a);
        } else {
            float spars=1.-smoothstep(.001,.024,seam*max(reach,.012));
            float rim=smoothstep(.955,1.,reach);
            tex=mix(vec3(.56,.32,.19),vec3(.88,.58,.34),.32*coarse+.36*reach+.08*grain);
            tex=mix(tex,vec3(.96,.66,.38),.40*thin*(1.-.6*leading)*taut);
            tex=mix(tex,vec3(.27,.165,.111),.96*outerBand);
            tex=mix(tex,vec3(.26,.15,.092),max(.84*spars,.48*rim))*mix(.78,1.,taut);
            float fur=(1.-smoothstep(.03,.36+.45*reach,st.x))*(.52+.48*smoothstep(0.,.40,reach));
            tex=mix(tex,vec3(.686,.631,.563)*(.92+.15*grain),fur);
            rough=mix(.55+.12*coarse,.83,fur);
            transmit=.92*thin*(1.-.94*outerBand)*(1.-.90*spars)*(1.-fur)*mix(.27,1.,taut);
            transmitCol=mix(vec3(.98,.54,.24),vec3(.75,.34,.14),outerBand)*1.15;
        }
    } else if(uHasRunnerTex>.5) {
        // Cleanly baked 2K PBR maps from 486K Tripo HD sculpt:
        //   Layer 0: RGB = sRGB Albedo, A = Ambient Occlusion
        //   Layer 1: RGB = Tangent-Space NormalGL, A = Roughness
        vec4 albAO=texture(runnerPack,vec3(mUV,0.));
        vec4 normRough=texture(runnerPack,vec3(mUV,1.));
        tex=albAO.rgb*mix(.88,1.,albAO.a);
        vec3 nSample=normRough.rgb*2.-1.;
        nSample.xy*=.42;
        nSample=normalize(nSample);
        n=registeredNormal(mUV,n,nSample);
        rough=clamp(normRough.a,.28,.95);
        if(part==73) {
            rough=.12;
        } else if(part==71) {
            float earThin=smoothstep(.15,.85,fract(st.x)/.99);
            transmit=.48*earThin;
            transmitCol=vec3(1.0,.58,.32);
            // Downy skin over cartilage: matt, like the wings.
            rough=clamp(rough,.62,.90);
        } else if(part==74) {
            float leaf=smoothstep(.48,.78,st.y);
            transmit=.35*leaf;
            transmitCol=vec3(.96,.56,.30);
        }
    } else if(part==73) {
        tex=vec3(.12,.077,.045); rough=.22;
    } else if(part==71) {
        float tip=smoothstep(.55,1.,fract(st.x)/.99);
        tex=mix(vec3(.42,.225,.155),vec3(.77,.58,.39),.42*grain+.44*coarse);
        tex=mix(tex,vec3(.25,.165,.12),.6*tip);
    } else {
        tex=mix(vec3(.34,.295,.247),vec3(.68,.58,.467),.43*coarse+.48*grain);
    }
    float night=clamp(uRunnerNight.x,0.,1.);
    float echo=clamp(uRunnerNight.y,0.,1.);
    float NoV=clamp(dot(n,view),0.,1.);
    // Eyes only: nocturnal pupil dilation, warm amber-gold tapetum lucidum
    // retroreflective eyeshine, and eyelid blink sweep (nose untouched).
    if(part==73 && abs(p.x)>.018 && p.y>.14 && p.z>-.245) {
        float blink=clamp(uRunnerExpr.x,0.,1.);
        if(night>.001) {
            vec2 eyePos=vec2((abs(p.x)-.031)/.0085,(p.y-.187)/.0075);
            float pupil=1.-smoothstep(.26,.74+.18*night,length(eyePos));
            tex=mix(tex,tex*vec3(.24,.20,.17),pupil*.58*night);
            float retro=pow(NoV,1.6);
            float gleam=(retro*(.76+.24*pupil)+.14*pupil)*night*(1.-blink);
            tex+=vec3(1.35,.82,.24)*gleam;
            rough=mix(rough,.06,night*(1.-blink)*.55);
        }
        if(blink>.001) {
            float eyeV=clamp((p.y-.1795)/.0150,0.,1.);
            float upperEdge=1.06-1.04*blink;
            float upperCover=smoothstep(upperEdge,upperEdge+.12,eyeV);
            float lowerEdge=-.10+.28*blink;
            float lowerCover=1.-smoothstep(lowerEdge-.06,lowerEdge+.06,eyeV);
            float lidCover=max(upperCover,lowerCover);
            float lidSeam=4.*upperCover*(1.-upperCover)*smoothstep(.05,.35,blink)
                         +exp(-pow((eyeV-.15)/.05,2.))*smoothstep(.80,1.,blink);
            vec3 lidTone=vec3(.58,.50,.42)*(.92+.12*coarse);
            vec3 lidCol=mix(lidTone,vec3(.24,.18,.13),.55*clamp(lidSeam,0.,1.));
            tex=mix(tex,lidCol,lidCover);
            rough=mix(rough,.82,lidCover);
        }
    } else if(night>.01 || (part==71 && echo>.005)) {
        if(night>.01 && part!=73) {
            float rim=pow(max(0.,1.-NoV),3.2);
            tex+=vec3(.18,.24,.34)*rim*(.018*night);
        }
        if(part==71 && echo>.005) {
            float earThin=smoothstep(.15,.85,fract(st.x)/.99);
            float pulse=echo*earThin;
            transmit=clamp(transmit+.24*pulse,0.,1.);
            transmitCol=mix(transmitCol,vec3(1.0,.62,.30),.45*pulse);
            tex+=vec3(.26,.13,.06)*(.085*pulse*(.45+.55*NoV));
        }
    }
}
)GLSL";

namespace cliff_flight {
// Values main.cpp binds for poseRunner(), in the order of the declarations
// in runnerPose.
struct RunnerUniforms {
  V3 pos, frameR, frameU, frameF;
  V3 wing, muscle, spring, spine, curve, head, ears, aero, life, trim, tail;
  std::array<float, 4> load;
  std::array<float, 4> expr;
  std::array<float, 4> climbTail;
  std::array<float, 4> tailYaw{0.f, 0.f, 0.f, 0.f};
  std::array<float, 4> tailPitch{0.f, 0.f, 0.f, 0.f};
  std::array<float, 2> tailRoll{0.f, 0.f};
  std::array<float, 2> night{0.f, 0.f};
  std::array<V3, 4> limbEnd, limbNorm;
};
inline RunnerUniforms runnerUniforms(const RunnerState &s) {
  RunnerUniforms u;
  u.pos = s.pos;
  u.frameR = s.frame.right;
  u.frameU = s.frame.up;
  u.frameF = s.frame.forward;
  u.wing = {s.phase, s.effort, s.spread};
  u.muscle = {s.braking, s.load, s.wingTrim};
  u.spring = {ease(s.coil / RunnerState::coilTime), s.releaseTime, s.lastCatch};
  u.spine = {s.tailTurn, s.climbPhase, s.climbing};
  u.curve = s.rig.spine;
  u.head = s.rig.head;
  u.ears = s.rig.ears;
  u.aero = s.rig.wingAero;
  u.life = s.rig.life;
  u.trim = s.rig.trim;
  u.tail = s.rig.tail;
  u.expr = {s.rig.expression.x, s.rig.expression.y, s.rig.expression.z,
            s.rig.wallFoldBack};
  u.climbTail = {s.rig.climbTail.x, s.rig.climbTail.y, s.rig.climbTail.z,
                 s.skidAmount};
  u.tailYaw = s.rig.tailYaw;
  u.tailPitch = s.rig.tailPitch;
  u.tailRoll = {s.rig.tailRoll, s.rig.tailFlutter};
  u.night = {s.nightAdapt, s.echoPing};
  for (int i = 0; i < 4; ++i) {
    // In the air the paws hang until there is something to reach for.
    float ready = s.contact == Contact::Air
                      ? std::max(s.braking, s.landingAnticipation)
                      : 0.f;
    u.load[i] = std::clamp(std::max(s.limbs[i].gripStrength, ready), 0.f, 1.f);
    u.limbEnd[i] = s.limbs[i].localEnd;
    u.limbNorm[i] = s.limbs[i].localNormal;
  }
  return u;
}

// The subset of GLSL that the rig core uses, in single precision.
namespace glsl {
struct vec3 {
  float x = 0, y = 0, z = 0;
  vec3() = default;
  vec3(float x, float y, float z) : x(x), y(y), z(z) {}
  vec3(V3 v) : x(v.x), y(v.y), z(v.z) {}
};
struct vec4 {
  float x = 0, y = 0, z = 0, w = 0;
  vec4() = default;
  vec4(float x, float y, float z, float w) : x(x), y(y), z(z), w(w) {}
  vec4(std::array<float, 4> a) : x(a[0]), y(a[1]), z(a[2]), w(a[3]) {}
};
inline vec3 operator+(vec3 a, vec3 b) {
  return {a.x + b.x, a.y + b.y, a.z + b.z};
}
inline vec3 operator-(vec3 a, vec3 b) {
  return {a.x - b.x, a.y - b.y, a.z - b.z};
}
inline vec3 operator*(vec3 a, float f) { return {a.x * f, a.y * f, a.z * f}; }
inline float dot(vec3 a, vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline vec3 cross(vec3 a, vec3 b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float sin(float a) { return std::sin(a); }
inline float cos(float a) { return std::cos(a); }
inline float tanh(float a) { return std::tanh(a); }
inline float exp(float a) { return std::exp(a); }
inline float pow(float a, float b) { return std::pow(a, b); }
inline float abs(float a) { return std::fabs(a); }
inline float min(float a, float b) { return a < b ? a : b; }
inline float max(float a, float b) { return a > b ? a : b; }
inline float clamp(float x, float a, float b) { return min(max(x, a), b); }
inline float mix(float a, float b, float t) { return a + (b - a) * t; }
inline vec3 mix(vec3 a, vec3 b, float t) { return a + (b - a) * t; }
inline float smoothstep(float a, float b, float x) {
  float t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
}

struct RigMirror {
  vec3 uRunnerWing, uRunnerMuscle, uRunnerSpring, uRunnerCurve, uRunnerAero,
      uRunnerLife, uRunnerTrim;
  vec4 uRunnerExpr, uRunnerClimbTail;
  explicit RigMirror(const RunnerState &s) {
    auto u = runnerUniforms(s);
    uRunnerWing = u.wing;
    uRunnerMuscle = u.muscle;
    uRunnerSpring = u.spring;
    uRunnerCurve = u.curve;
    uRunnerAero = u.aero;
    uRunnerLife = u.life;
    uRunnerTrim = u.trim;
    uRunnerExpr = u.expr;
    uRunnerClimbTail = u.climbTail;
  }
  CLIFF_RUNNER_RIG_CORE
};
} // namespace glsl

// Wing tips exactly where poseRunner() draws them: side -1 left, +1 right.
inline V3 wingTipLocal(const RunnerState &s, float side) {
  auto p = glsl::RigMirror(s).wingTipPoint(side);
  return {p.x, p.y, p.z};
}
inline V3 wingTipWorld(const RunnerState &s, float side) {
  return s.frame.toWorldPoint(s.pos, wingTipLocal(s, side));
}
} // namespace cliff_flight
#undef CLIFF_RUNNER_RIG_CORE
#undef CLIFF_RUNNER_TEXT
#undef CLIFF_RUNNER_TEXT_
