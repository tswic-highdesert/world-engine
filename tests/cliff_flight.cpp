#include "flight_demo.hpp"
#include "flight_mesh.hpp"
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace cliff_flight;

void require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}

Runner freeFlight(Input input, int ticks) {
  Runner s;
  s.pos = {-90, 90, -122};
  s.velocity = {0, 0, -9};
  s.contact = Contact::Air;
  for (int i = 0; i < ticks; ++i)
    s.step(input, i * dt, 0);
  return s;
}

int main() {
  // 1. Core aerodynamics: trim glide, dive-tuck speed & zoom pull-out, stall,
  //    coordinated bank & level-off, braking flare.
  auto glide = freeFlight({}, 480);
  require(glide.pos.z < -150 && glide.pos.y < 89 && glide.speed > 6,
          "Hands-off glide lost trim or momentum");

  Input dive;
  dive.pitch = -.8f;
  auto fast = freeFlight(dive, 480);
  require(fast.speed > glide.speed + 4 && fast.pos.y < glide.pos.y - 6 &&
              fast.wingSweep > .5f,
          "Dive must tuck wings and exchange altitude for speed");

  float pullStartY = fast.pos.y;
  float peakLoad = 0.f;
  for (int i = 0; i < 180; ++i) {
    fast.step({0, .75f, false, false}, 4.f + i * dt, 0);
    peakLoad = std::max(peakLoad, fast.load);
  }
  require(fast.pos.y > pullStartY + 3.5f && peakLoad > 1.4f,
          "Dive pull-out must convert speed into zoom climb and wing load");

  Input pull;
  pull.pitch = .8f;
  auto stalled = freeFlight(pull, 480);
  require(stalled.pos.y < glide.pos.y && stalled.separation > .4f,
          "Holding high incidence must shed lift");

  Input bank;
  bank.bank = .65f;
  auto turn = freeFlight(bank, 240);
  require(turn.pos.x > -84 && turn.yaw > 1 && turn.bank > .5f,
          "Bank must curve the flight path");
  for (int i = 0; i < 240; ++i)
    turn.step({}, 2 + i * dt, 0);
  require(std::abs(turn.bank) < .04f && turn.speed > 5,
          "Releasing bank must unload while retaining airspeed");

  Input flare;
  flare.flare = true;
  auto slow = freeFlight(flare, 120);
  require(slow.speed < freeFlight({}, 120).speed - 1,
          "Flare must brake before stall");

  // 2. Water-skim ground effect & spray, plus Space water-launch recovery.
  Runner skim;
  skim.pos = {perch(1).center.x - 10.f, sea + .35f, perch(1).center.z + 25.f};
  skim.velocity = {0, 0, -10.f};
  skim.contact = Contact::Air;
  skim.step({}, 0, 0);
  require(skim.groundEffect > .5f && skim.skimSpray > .2f,
          "Low pass over Brackwater must trigger ground effect and skim spray");

  Runner splash;
  splash.pos = {perch(1).center.x - 10.f, sea + .14f, perch(1).center.z + 25.f};
  splash.contact = Contact::Water;
  splash.step({0, 0, true, false}, 0, 0);
  require(splash.contact == Contact::Air && splash.velocity.y > 2.f,
          "Space in water must power-launch back into air");

  // 3. Level-ground physical locomotion: pinned paws, walk/trot/gallop bands,
  //    in-place turning steps, paw events, and running takeoff.
  Runner ground;
  ground.startOnGround();
  float initialY = ground.pos.y;
  uint32_t pawStart = ground.pawEventCount;
  float maxPinDrift = 0.f;
  float walkSpeed = 0.f, gallopSpeed = 0.f;
  std::array<V3, 4> prevPin{};
  std::array<bool, 4> wasPlanted{};
  for (int i = 0; i < 4; ++i) {
    prevPin[i] = ground.limbs[i].worldGrip;
    wasPlanted[i] = ground.limbs[i].planted;
  }
  for (int i = 0; i < 360; ++i) {
    Input cmd;
    cmd.pitch = i < 150 ? .38f : 1.f;
    ground.step(cmd, i * dt, 0);
    for (int l = 0; l < 4; ++l) {
      if (ground.limbs[l].planted && wasPlanted[l])
        maxPinDrift =
            std::max(maxPinDrift, length(ground.limbs[l].worldGrip - prevPin[l]));
      prevPin[l] = ground.limbs[l].worldGrip;
      wasPlanted[l] = ground.limbs[l].planted;
    }
    if (i == 130)
      walkSpeed = ground.groundSpeed;
    if (i == 350)
      gallopSpeed = ground.groundSpeed;
  }
  require(maxPinDrift < 1e-4f,
          "Planted paws must remain pinned in world space during walking/gallop");
  require(walkSpeed > 1.0f && walkSpeed < 3.0f && gallopSpeed > 4.5f,
          "Ground gait must progress cleanly from walk to bounding gallop");
  require(ground.pawEventCount > pawStart + 8,
          "Walking and galloping must emit tactile paw contact events");

  // Turning in place must lift and step paws rather than sliding on ice.
  Runner pivot;
  pivot.startOnGround();
  uint32_t pivotPaws = pivot.pawEventCount;
  for (int i = 0; i < 180; ++i)
    pivot.step({.9f, 0.f, false, false}, i * dt, 0);
  require(std::abs(pivot.yaw) > 1.2f && pivot.pawEventCount > pivotPaws + 2,
          "Turning in place must step paws physically around");

  // Standing ground takeoff climbs under powered strokes.
  Runner takeoff;
  takeoff.startOnGround();
  float takeoffStartY = takeoff.pos.y;
  for (int i = 0; i < 180; ++i)
    takeoff.step({0, .22f, true, false}, i * dt, 0);
  require(takeoff.contact == Contact::Air && takeoff.pos.y > takeoffStartY + 2,
          "Level-ground takeoff must gain height on powered strokes");

  // Tap launch coil & full beat commitment.
  Runner tap;
  tap.step({0, 0, true, false}, 0, 0);
  require(tap.coil > 0 && tap.contact == Contact::Shelf,
          "A tap must load the legs before the feet leave the perch");
  for (int i = 1; i < 18; ++i)
    tap.step({}, i * dt, 0);
  require(tap.stroke > .45f, "A brief tap must finish its power stroke");
  for (int i = 18; i < 170; ++i)
    tap.step({}, i * dt, 0);
  require(!tap.flapping && tap.effort < .01f,
          "A released stroke must settle into glide");

  // 4. Windward ridge updraft & spanwise gust roll.
  auto p = perch(1).center;
  require(windAt(p + V3{-5, 3, 0}, 2, 1).y >
              windAt(p + V3{7, 3, 0}, 2, 1).y + 3,
          "Windward lift and lee must differ across the stump");
  Runner gust;
  gust.pos = p + V3{-8, 3, 1};
  gust.contact = Contact::Air;
  gust.velocity = {0, 0, -8};
  gust.step({}, 0);
  require(std::abs(gust.gustRoll) > .25f && std::abs(gust.rollRate) > .009f,
          "Wind gradient at the two tips must roll the animal hands-off");

  // 5. Full habitat: 4-way bark climbing + two-stage bark catch + crossing.
  std::vector<Vertex> habitat;
  appendForest(habitat);
  appendCrossing(habitat);
  ContactMesh solids;
  solids.build(habitat);

  // Verify lateral bark traversal around perch trunk (A/D wraps circumference).
  Runner climber;
  auto trunkP = perch(1);
  climber.pos = trunkP.center + V3{0, -3.5f, trunkP.radius + .24f};
  climber.velocity = {0, 0, -5.f};
  climber.contact = Contact::Air;
  for (int i = 0; i < 60 && climber.contact == Contact::Air; ++i)
    climber.step({0, 0, false, true}, i * dt, 0, &solids);
  require(climber.contact == Contact::Bark,
          "Flaring into trunk must latch onto bark");
  require(climber.limbs[0].planted && climber.limbs[1].planted &&
              !climber.limbs[2].planted,
          "Two-stage bark catch must pin forepaws before hindfeet land");
  float startAngle =
      std::atan2(climber.pos.x - trunkP.center.x, climber.pos.z - trunkP.center.z);
  for (int i = 0; i < 240; ++i)
    climber.step({.85f, .35f, false, false}, 1.f + i * dt, 0, &solids);
  float endAngle =
      std::atan2(climber.pos.x - trunkP.center.x, climber.pos.z - trunkP.center.z);
  require(std::abs(std::remainder(endAngle - startAngle, 2 * pi)) > .20f &&
              climber.catchStage > .95f,
          "Bark climbing must complete hindfoot lock and wrap laterally around trunk");

  // Full 19-second Brackwater Reach crossing round trip.
  Runner s;
  DemoPilot pilot;
  int catches = 0;
  float climb = 0, maxSpeed = 0, minCamDist = 99.f;
  for (int i = 0; i < 120 * 19; ++i) {
    auto previous = s.contact;
    auto before = s.pos;
    auto previousEye = s.eye;
    s.step(pilot.controls(s, i * dt), i * dt, 1, &solids);
    maxSpeed = std::max(maxSpeed, s.speed);
    minCamDist = std::min(minCamDist, length(s.eye - s.pos));
    if (previous == Contact::Air && s.contact == Contact::Bark) {
      ++catches;
      require(s.spread > .75f && s.impact > .3f,
              "Forepaws must catch with the braking wings still open");
    }
    require(length(s.eye - previousEye) < .24f,
            "Changing shoulders at the fork must keep the shot continuous");
    require(length(s.eye - s.pos) > .76f,
            "The chase camera cut inside the wingspan beside the landing trunk");
    if (previous == Contact::Bark && s.contact == Contact::Bark)
      climb += std::max(0.f, s.pos.y - before.y);
    require(s.contact != Contact::Water && s.contact != Contact::Boundary,
            "Crossing missed the landing");
    require(std::isfinite(s.eye.x + s.look.y + s.pos.z + s.speed),
            "Invalid flight state");
  }
  require(pilot.leg == 2 && catches == 2 && climb > .8f &&
              s.contact != Contact::Air,
          "The real crossing must finish both bark catches and climb back onto "
          "wood");
  require(initialY > sea, "Ground spawn must start on dry meadow");

  // A bird's wingbeat. The tip is forward and low at the bottom of the power
  // stroke and aft and high at the top, the wrist folds the hand in on the
  // way up, and the stroke runs at full span on the way down.
  {
    RunnerState beat;
    beat.contact = Contact::Air;
    beat.spread = beat.effort = beat.load = 1;
    auto tip = [&](float phase) {
      beat.phase = phase;
      return wingTipLocal(beat, 1);
    };
    V3 top = tip(0), down = tip(.5f * pi), bottom = tip(pi), up = tip(1.4f * pi);
    require(top.y > bottom.y + .25f && bottom.z < top.z - .12f,
            "The power stroke must drive the wing tip down and forward");
    require(down.x > .85f && up.x < down.x - .22f,
            "The recovery stroke must fold the wrist and shed span");
    require(tip(1.9f * pi).x > up.x + .12f,
            "The hand must open again before the top of the stroke");
    beat.effort = 0;
    V3 glide = tip(0);
    beat.rig.trim = {1, 1, 0};
    require(length(tip(0) - glide) > .02f,
            "A gliding wing tip must answer its trim");
  }

  // Standing at ease the animal is never still for long, its paws stay
  // where they are, it shakes its coat every eight to fourteen seconds, and
  // the same run replays to the bit.
  {
    auto stand = [](std::vector<float> &shakes, float &headTravel) {
      Runner idle;
      idle.startOnGround();
      std::array<V3, 4> pins{};
      bool shaking = false;
      V3 lastHead{};
      float pawDrift = 0;
      for (int i = 0; i < 40 * 120; ++i) {
        idle.step({}, i * dt, 0);
        if (i == 240)
          for (int k = 0; k < 4; ++k)
            pins[k] = idle.limbs[k].worldGrip;
        if (i > 240) {
          for (int k = 0; k < 4; ++k)
            pawDrift = std::max(pawDrift, length(idle.limbs[k].worldGrip - pins[k]));
          headTravel += length(idle.rig.head - lastHead);
        }
        lastHead = idle.rig.head;
        bool now = idle.rig.life.x > .05f;
        if (now && !shaking)
          shakes.push_back(i * dt);
        shaking = now;
        require(std::isfinite(idle.rig.head.x + idle.rig.ears.x + idle.rig.tail.z +
                              idle.rig.life.y + idle.pos.y),
                "Idle rig state must stay finite");
      }
      require(pawDrift < .002f, "Planted paws must not move while the animal idles");
      return idle;
    };
    std::vector<float> shakes, again;
    float travel = 0, travelAgain = 0;
    Runner first = stand(shakes, travel), second = stand(again, travelAgain);
    require(shakes.size() >= 3, "The animal must shake its coat at a stand");
    for (size_t i = 1; i < shakes.size(); ++i)
      require(shakes[i] - shakes[i - 1] > 8.f && shakes[i] - shakes[i - 1] < 15.5f,
              "Coat shakes must come eight to fourteen seconds apart");
    require(travel > 6.f, "The head must look about while the animal stands");
    require(shakes == again && travel == travelAgain &&
                first.rig.head.x == second.rig.head.x,
            "Idle behaviour must replay exactly");
  }

  // 6. Camera-relative steering & agile 180-degree turn-around.
  {
    Runner steer;
    steer.startOnGround();
    float startX = steer.pos.x;
    Input rightCmd;
    rightCmd.cameraRelative = true;
    rightCmd.cameraYaw = 0.f;
    rightCmd.bank = 1.f;
    for (int i = 0; i < 180; ++i)
      steer.step(rightCmd, i * dt, 0);
    require(steer.contact == Contact::Ground && steer.forward().x > .9f &&
                steer.pos.x > startX + 3.f && steer.groundSpeed > 3.f,
            "Camera-relative bank=1 with cameraYaw=0 must turn right toward +X");

    Runner whip;
    whip.startOnGround();
    Input fwdCmd;
    fwdCmd.cameraRelative = true;
    fwdCmd.cameraYaw = 0.f;
    fwdCmd.pitch = 1.f;
    for (int i = 0; i < 180; ++i)
      whip.step(fwdCmd, i * dt, 0);
    require(whip.forward().z < -.9f && whip.groundSpeed > 4.f,
            "Camera-relative pitch=1 must sprint toward -Z");

    float turnStartZ = whip.pos.z;
    float peakSkid = 0.f;
    Input backCmd;
    backCmd.cameraRelative = true;
    backCmd.cameraYaw = 0.f;
    backCmd.pitch = -1.f;
    for (int i = 0; i < 210; ++i) {
      whip.step(backCmd, 1.5f + i * dt, 0);
      peakSkid = std::max(peakSkid, whip.skidAmount);
    }
    require(whip.contact == Contact::Ground && whip.forward().z > .9f &&
                dot(whip.velocity, whip.forward()) > 3.f &&
                whip.pos.z > turnStartZ + 1.5f && peakSkid > .2f,
            "Camera-relative pitch=-1 must whip 180 degrees toward +Z instead "
            "of slow back-pedaling");
  }

  // 7. Walk/stalk modifier caps ground speed cleanly below 2.0 m/s.
  {
    Runner stalk;
    stalk.startOnGround();
    Input stalkCmd;
    stalkCmd.pitch = 1.f;
    stalkCmd.walkMod = true;
    float maxStalkSpeed = 0.f;
    for (int i = 0; i < 240; ++i) {
      stalk.step(stalkCmd, i * dt, 0);
      maxStalkSpeed = std::max(maxStalkSpeed, stalk.groundSpeed);
    }
    require(stalk.contact == Contact::Ground && stalk.groundSpeed > 1.2f &&
                stalk.groundSpeed < 2.0f && maxStalkSpeed < 2.0f,
            "walkMod=true must cap ground speed cleanly in stalking walk band");

    Runner stalkCam;
    stalkCam.startOnGround();
    stalkCmd.cameraRelative = true;
    stalkCmd.cameraYaw = 0.f;
    float maxCamStalk = 0.f;
    for (int i = 0; i < 240; ++i) {
      stalkCam.step(stalkCmd, i * dt, 0);
      maxCamStalk = std::max(maxCamStalk, stalkCam.groundSpeed);
    }
    require(stalkCam.contact == Contact::Ground &&
                stalkCam.groundSpeed > 1.2f && stalkCam.groundSpeed < 2.0f &&
                maxCamStalk < 2.0f,
            "Camera-relative walkMod=true must also cap speed below 2.0 m/s");
  }

  // 8. Terrestrial pounce-hop & mid-air flight unfold.
  {
    Runner hopper;
    hopper.startOnGround();
    Input sprint;
    sprint.pitch = 1.f;
    for (int i = 0; i < 180; ++i)
      hopper.step(sprint, i * dt, 0);
    float hSpdBefore = std::hypot(hopper.velocity.x, hopper.velocity.z);
    float hopStartY = hopper.pos.y;
    require(hSpdBefore > 4.f, "Runner must build speed before pounce-hop");

    Input hopCmd;
    hopCmd.pitch = 1.f;
    hopCmd.hop = true;
    hopper.step(hopCmd, 1.5f, 0);
    require(hopper.contact == Contact::Air && hopper.hopping &&
                !hopper.flapping && hopper.spread < .45f,
            "hop=true on ground must launch a folded-wing pounce-hop");

    float maxHopSpread = hopper.spread;
    float peakHopY = hopper.pos.y;
    for (int i = 1; i <= 24; ++i) {
      hopper.step(sprint, 1.5f + i * dt, 0);
      require(hopper.contact == Contact::Air && hopper.hopping &&
                  !hopper.flapping,
              "Pounce-hop must remain airborne with hopping=true before unfold");
      maxHopSpread = std::max(maxHopSpread, hopper.spread);
      peakHopY = std::max(peakHopY, hopper.pos.y);
    }
    float hSpdMid = std::hypot(hopper.velocity.x, hopper.velocity.z);
    require(maxHopSpread < .45f && peakHopY > hopStartY + .45f &&
                hSpdMid > hSpdBefore * .78f,
            "Pounce-hop must keep wings folded/balance-flared and preserve "
            "horizontal momentum");

    Input unfold;
    unfold.beat = true;
    for (int i = 0; i < 6; ++i)
      hopper.step(unfold, 1.75f + i * dt, 0);
    require(hopper.contact == Contact::Air && !hopper.hopping &&
                hopper.flapping && hopper.spread > .7f,
            "Pressing beat=true mid-hop must unfold wings into powered flight");

    // A full terrestrial hop without beat stays folded and lands on ground.
    Runner shortHop;
    shortHop.startOnGround();
    Input tapHop;
    tapHop.hop = true;
    shortHop.step(tapHop, 0.f, 0);
    float maxAirSpread = shortHop.spread;
    bool landed = false;
    for (int i = 1; i < 180; ++i) {
      shortHop.step({}, i * dt, 0);
      if (shortHop.contact == Contact::Air)
        maxAirSpread = std::max(maxAirSpread, shortHop.spread);
      if (shortHop.contact == Contact::Ground) {
        landed = true;
        break;
      }
    }
    require(landed && maxAirSpread < .45f,
            "Uninterrupted pounce-hop must stay folded and land cleanly");
  }

  // 9. Coyote time & jump buffer.
  {
    // Build a sheer flat ledge with open air below so walking off the rim
    // triggers a genuine step-off (no side wall to wrap onto).
    Runner coyote;
    coyote.startOnGround();
    float ledgeY = floorAt(coyote.pos) + 5.f;
    V3 lc{coyote.pos.x, ledgeY, coyote.pos.z};
    std::vector<Vertex> ledgeVerts;
    auto pushTri = [&](V3 a, V3 b, V3 c) {
      Vertex va{}, vb{}, vc{};
      va.pos = a;
      vb.pos = b;
      vc.pos = c;
      va.normal = vb.normal = vc.normal = {0, 1, 0};
      va.kind = vb.kind = vc.kind = 11.f;
      ledgeVerts.push_back(va);
      ledgeVerts.push_back(vb);
      ledgeVerts.push_back(vc);
    };
    V3 p00{lc.x - 2.f, ledgeY, lc.z - 1.5f};
    V3 p10{lc.x + 2.f, ledgeY, lc.z - 1.5f};
    V3 p11{lc.x + 2.f, ledgeY, lc.z + 2.5f};
    V3 p01{lc.x - 2.f, ledgeY, lc.z + 2.5f};
    pushTri(p00, p01, p11);
    pushTri(p00, p11, p10);
    ContactMesh ledge;
    ledge.build(ledgeVerts);

    coyote.pos = {lc.x, ledgeY + RestRig::nominalHeight, lc.z + 1.5f};
    coyote.contact = Contact::Ground;
    coyote.surfaceKind = SurfaceKind::Rock;
    coyote.limbsBound = true;
    coyote.locomotion.resetLimbs(coyote, &ledge);

    Input walkOff;
    walkOff.pitch = .75f;
    bool steppedOff = false;
    int offTick = 0;
    for (int i = 0; i < 300; ++i) {
      coyote.step(walkOff, i * dt, 0, &ledge);
      if (coyote.contact == Contact::Air) {
        steppedOff = true;
        offTick = i;
        break;
      }
    }
    require(steppedOff && !coyote.hopping && coyote.coyoteTimer > .08f,
            "Stepping off ledge must enter Air with active coyote timer");
    // Wait 0.05s (< 0.10s) while falling, then trigger hop.
    for (int i = 1; i <= 6; ++i)
      coyote.step({}, (offTick + i) * dt, 0, &ledge);
    require(coyote.contact == Contact::Air && coyote.coyoteTimer > 0.f,
            "Coyote window must remain open within 0.10s of stepping off");
    Input coyoteHop;
    coyoteHop.hop = true;
    coyote.step(coyoteHop, (offTick + 7) * dt, 0, &ledge);
    require(coyote.contact == Contact::Air && coyote.hopping &&
                coyote.velocity.y > 3.5f,
            "Pressing hop within 0.10s of stepping off ledge must still jump");

    // Jump buffer: press hop shortly before touchdown and fire on landing.
    Runner buf;
    buf.startOnGround();
    Input tapHop;
    tapHop.hop = true;
    buf.step(tapHop, 0.f, 0);
    require(buf.contact == Contact::Air && buf.hopping,
            "Initial hop must leave ground for jump-buffer test");
    bool buffered = false;
    bool touchedDown = false;
    bool firedOnLanding = false;
    for (int i = 1; i < 240; ++i) {
      Input cmd;
      if (!buffered && buf.contact == Contact::Air && buf.velocity.y < -1.5f &&
          buf.pos.y - floorAt(buf.pos) < .45f) {
        cmd.hop = true;
        buffered = true;
      }
      buf.step(cmd, i * dt, 0);
      if (buffered && !touchedDown && buf.contact == Contact::Ground) {
        touchedDown = true;
      } else if (touchedDown && buf.contact == Contact::Air && buf.hopping &&
                 buf.velocity.y > 3.5f) {
        firedOnLanding = true;
        break;
      }
    }
    require(buffered && touchedDown && firedOnLanding,
            "Pressing hop shortly before touchdown must buffer and fire on "
            "landing");
  }

  // 10. Fast climbing, directional wall-jump, momentum-preserving mantle, and
  //     climbing camera look-up.
  {
    Runner climbR;
    auto tall = perch(0);
    climbR.pos = tall.center + V3{0, -9.f, tall.radius + .24f};
    climbR.velocity = {0, 0, -5.f};
    climbR.contact = Contact::Air;
    for (int i = 0; i < 60 && climbR.contact == Contact::Air; ++i)
      climbR.step({0, 0, false, true}, i * dt, 0, &solids);
    require(climbR.contact == Contact::Bark,
            "Flaring into tall trunk must latch onto bark");

    Input upCmd;
    upCmd.pitch = 1.f;
    float yAfterCatch = 0.f;
    float maxClimbTailX = 0.f, maxClimbTailY = 0.f;
    for (int i = 0; i < 180; ++i) {
      climbR.step(upCmd, 1.f + i * dt, 0, &solids);
      if (i == 60)
        yAfterCatch = climbR.pos.y;
      if (i >= 60) {
        maxClimbTailX = std::max(maxClimbTailX, climbR.rig.climbTail.x);
        maxClimbTailY = std::max(maxClimbTailY, climbR.rig.climbTail.y);
      }
    }
    float sustainedClimbSpeed = (climbR.pos.y - yAfterCatch) / (119.f * dt);
    require(climbR.contact == Contact::Bark && sustainedClimbSpeed > 2.2f,
            "Sustained upward bark climbing speed must exceed 2.2 m/s");
    require(maxClimbTailY > .05f && maxClimbTailX > .1f,
            "Upward climbing must set positive tail wall clearance and droop");
    require(climbR.look.y > climbR.pos.y + .15f,
            "Upward bark climb must aim camera look.y above pos.y");

    // Directional wall-jump biases horizontal velocity with bank.
    // Launch off the smooth perch trunk cylinder (no adjacent flute ridge to
    // deflect one side) so the pure lateral bank impulse is measured cleanly.
    Runner wjBase;
    wjBase.pos = tall.center + V3{0, -6.f, tall.radius + .24f};
    wjBase.velocity = {0, 0, -5.f};
    wjBase.contact = Contact::Air;
    for (int i = 0; i < 60 && wjBase.contact == Contact::Air; ++i)
      wjBase.step({0, 0, false, true}, i * dt, 0, nullptr);
    for (int i = 0; i < 45; ++i)
      wjBase.step({}, 1.f + i * dt, 0, nullptr);
    require(wjBase.contact == Contact::Bark,
            "Wall-jump base runner must latch onto bark");
    Runner wjRight = wjBase;
    Runner wjLeft = wjBase;
    V3 n = safeUnit(wjBase.gripNormal, wjBase.surfaceUp);
    V3 wallUp = safeUnit(V3{0, 1, 0} - n * n.y);
    V3 wallRight = cross(wallUp, n);
    Input jumpRight, jumpLeft;
    jumpRight.hop = true;
    jumpRight.bank = 1.f;
    jumpLeft.hop = true;
    jumpLeft.bank = -1.f;
    wjRight.step(jumpRight, 2.f, 0, nullptr);
    wjLeft.step(jumpLeft, 2.f, 0, nullptr);
    require(wjRight.contact == Contact::Air && wjRight.hopping &&
                wjLeft.contact == Contact::Air && wjLeft.hopping,
            "Wall-jump must launch off bark into hopping flight");
    require(dot(wjRight.velocity, n) > 2.5f && dot(wjLeft.velocity, n) > 2.5f &&
                dot(wjRight.velocity - wjLeft.velocity, wallRight) > 5.5f,
            "Wall-jump must bias launch velocity laterally with bank");

    // Momentum-preserving mantle over trunk rim onto shelf.
    Runner mantler;
    auto rim = perch(1);
    mantler.pos = rim.center + V3{0, -1.6f, rim.radius + .24f};
    mantler.velocity = {0, 0, -5.f};
    mantler.contact = Contact::Air;
    for (int i = 0; i < 60 && mantler.contact == Contact::Air; ++i)
      mantler.step({0, 0, false, true}, i * dt, 0, &solids);
    require(mantler.contact == Contact::Bark,
            "Mantler must catch bark below rim");
    bool sawMantle = false;
    float mantleExitSpeed = 0.f;
    for (int i = 0; i < 360; ++i) {
      bool wasMantling = mantler.mantling;
      mantler.step(upCmd, 1.f + i * dt, 0, &solids);
      if (mantler.mantling)
        sawMantle = true;
      if (wasMantling && !mantler.mantling) {
        mantleExitSpeed = length(mantler.velocity);
        break;
      }
    }
    require(sawMantle && mantler.contact == Contact::Shelf &&
                mantleExitSpeed > 2.5f,
            "Climbing over trunk lip must mantle cleanly and preserve forward "
            "exit momentum");
  }

  // 11. Living creature telemetry: blinking, exertion breathing, wet
  //     coat-shake, and water dog-paddle swimming.
  {
    Runner blinkR;
    blinkR.startOnGround();
    float maxBlink = 0.f;
    for (int i = 0; i < 600; ++i) {
      blinkR.step({}, i * dt, 0);
      maxBlink = std::max(maxBlink, blinkR.rig.expression.x);
    }
    require(maxBlink > .5f && blinkR.rig.expression.x < .05f,
            "Idle runner must blink procedurally and reopen eyelids");

    Runner exertR;
    exertR.startOnGround();
    Input runCmd;
    runCmd.pitch = 1.f;
    for (int i = 0; i < 360; ++i)
      exertR.step(runCmd, i * dt, 0);
    float peakExert = exertR.rig.expression.y;
    for (int i = 0; i < 360; ++i)
      exertR.step({}, 3.f + i * dt, 0);
    float idleExert = exertR.rig.expression.y;
    require(peakExert > .25f && idleExert < peakExert - .10f,
            "Exertion breathing must rise during gallop and decay at idle");

    Runner wetR;
    wetR.startOnGround();
    wetR.wetLevel = 1.f;
    float maxWetShake = 0.f;
    for (int i = 0; i < 360; ++i) {
      wetR.step({}, i * dt, 0);
      maxWetShake = std::max(maxWetShake, wetR.rig.life.x);
    }
    require(maxWetShake > .5f && wetR.wetLevel < .5f,
            "wetLevel=1 must trigger eager coat-shake and dry the coat");

    Runner paddle;
    paddle.pos = {perch(1).center.x - 10.f, sea + .14f,
                  perch(1).center.z + 25.f};
    paddle.contact = Contact::Water;
    paddle.seaLevel = sea;
    float swimStartZ = paddle.pos.z;
    float minFLz = 1e9f, maxFLz = -1e9f, minHLz = 1e9f, maxHLz = -1e9f;
    for (int i = 0; i < 180; ++i) {
      paddle.step(runCmd, i * dt, 0);
      minFLz = std::min(minFLz, paddle.limbs[0].localEnd.z);
      maxFLz = std::max(maxFLz, paddle.limbs[0].localEnd.z);
      minHLz = std::min(minHLz, paddle.limbs[2].localEnd.z);
      maxHLz = std::max(maxHLz, paddle.limbs[2].localEnd.z);
    }
    require(paddle.contact == Contact::Water &&
                swimStartZ - paddle.pos.z > 1.0f &&
                (maxFLz - minFLz) > .05f && (maxHLz - minHLz) > .05f,
            "Water paddling with pitch=1 must move forward and cycle swim "
            "limbs");
  }

  // 12. Chase camera sprint pullback vs idle.
  {
    Runner camR;
    camR.startOnGround();
    for (int i = 0; i < 240; ++i)
      camR.step({}, i * dt, 0);
    float idleDist = length(camR.eye - camR.pos);
    Input sprintCmd;
    sprintCmd.pitch = 1.f;
    for (int i = 0; i < 360; ++i)
      camR.step(sprintCmd, 2.f + i * dt, 0);
    float gallopDist = length(camR.eye - camR.pos);
    require(gallopDist > idleDist + .18f,
            "Galloping must pull chase camera distance back compared to idle");
  }

  // 13. 4-station flexible whip-chain tail articulation (gallop S-wave, turn
  // whip, leaf-vane roll, and flight wingbeat wave).
  {
    Runner tailR;
    tailR.startOnGround();
    Input sprintCmd;
    sprintCmd.pitch = 1.f;
    float minTipP = 1e9f, maxTipP = -1e9f, maxSBend = 0.f;
    for (int i = 0; i < 360; ++i) {
      tailR.step(sprintCmd, i * dt, 0);
      for (int j = 0; j < 4; ++j) {
        require(std::isfinite(tailR.rig.tailYaw[j]) &&
                    std::isfinite(tailR.rig.tailPitch[j]),
                "Tail chain angles must remain finite");
      }
      if (i > 120) {
        minTipP = std::min(minTipP, tailR.rig.tailPitch[3]);
        maxTipP = std::max(maxTipP, tailR.rig.tailPitch[3]);
        maxSBend = std::max(
            maxSBend, std::fabs(tailR.rig.tailPitch[3] - tailR.rig.tailPitch[0]));
      }
    }
    require(maxTipP - minTipP > .60f && maxSBend > .35f,
            "Gallop must drive a large multi-joint tail pitch wave and S-bend");

    // Hard turn must whip the tail laterally and roll the leaf vane.
    Input turnCmd;
    turnCmd.pitch = 1.f;
    turnCmd.bank = 1.f;
    float maxYaw = 0.f, maxRoll = 0.f;
    for (int i = 0; i < 120; ++i) {
      tailR.step(turnCmd, 3.f + i * dt, 0);
      maxYaw = std::max(maxYaw, std::fabs(tailR.rig.tailYaw[2]));
      maxRoll = std::max(maxRoll, std::fabs(tailR.rig.tailRoll));
    }
    require(maxYaw > .35f && maxRoll > .25f,
            "Sharp turning must whip tail laterally and roll the leaf vane");
  }
  std::cout << "All Cliff Runner v2 checks passed: " << catches
            << " bark catches, " << climb << " m climbed on bark, " << maxSpeed
            << " m/s peak airspeed, " << minCamDist
            << " m min camera clearance, walk " << walkSpeed
            << " m/s -> gallop " << gallopSpeed << " m/s, pin drift "
            << maxPinDrift << " m\n";
}
