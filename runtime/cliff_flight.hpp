#pragma once
#include "flight_aero.hpp"
#include "flight_locomotion.hpp"
#include "flight_state.hpp"

// Unified Cliff Runner facade combining physical limb-grabbing surface
// locomotion (flight_locomotion.hpp) with 3D aerodynamic flight and chase
// camera (flight_aero.hpp).
namespace cliff_flight {

struct Runner : public RunnerState {
  LocomotionSolver locomotion{};
  bool limbsBound = false;

  Runner() {
    pos = perch(0).center + V3{0, RestRig::nominalHeight, -1.35f};
    contact = Contact::Shelf;
    surfaceKind = SurfaceKind::Shelf;
    tree = 0;
    gripNormal = {0, 1, 0};
    surfaceUp = {0, 1, 0};
    frame = BodyFrame::fromYawPitchBank(0.f, 0.f, 0.f);
    eye = pos + V3{.42f, .72f, 1.80f};
    look = pos + V3{0, .20f, -.80f};
    locomotion.resetLimbs(*this, nullptr);
    updateWingtips(*this);
  }

  void startOnGround() {
    auto home = perch(0).center;
    // Sunlit open meadow clearing south of the shore grove: wide golden grass
    // ahead for walking, galloping and running takeoffs, with fluted shore
    // trunks and boulders right ahead to sprint up and climb.
    pos = {home.x + 12.f, 0, home.z + 22.f};
    pos.y = floorAt(pos) + RestRig::nominalHeight;
    velocity = {};
    yaw = bodyYaw = 0.f;
    pitch = bodyPitch = bodyPitchRate = pitchRate = 0.f;
    bank = rollRate = 0.f;
    phase = effort = stroke = load = speed = spread = braking = 0.f;
    wingSweep = groundEffect = skimSpray = separation = gustRoll = 0.f;
    coil = impact = releaseTime = lastCatch = catchStage = 0.f;
    groundSpeed = gaitBlend = climbing = climbPhase = 0.f;
    wingTrim = tailTurn = lensSpeed = cameraRoll = cameraShake = 0.f;
    orbitYaw = orbitPitch = 0.f;
    cameraZoom = 1.f;
    cameraCarry = {};
    hopping = false;
    hopTime = coyoteTimer = jumpBuffer = 0.f;
    skidAmount = exertion = blink = wetLevel = climbSlide = 0.f;
    seaLevel = sea;
    rig.expression = {};
    rig.climbTail = {};
    rig.wallFoldBack = 0.f;
    flapping = beatHeld = mantling = false;
    contact = Contact::Ground;
    surfaceKind = SurfaceKind::Ground;
    tree = -1;
    gripNormal = {0, 1, 0};
    surfaceUp = {0, 1, 0};
    frame = BodyFrame::fromYawPitchBank(0.f, 0.f, 0.f);
    eye = pos + V3{.40f, .70f, 1.75f};
    look = pos + V3{0, .20f, -.80f};
    limbsBound = false;
    locomotion.resetLimbs(*this, nullptr);
    updateWingtips(*this);
  }

  // Afloat on Brackwater: W paddles, A/D turns (or camera-relative steering),
  // Space power-launches into air, and shoaling water walks smoothly onto shore.
  void swim(Input in, float time, bool launch, const ContactMesh *obstacles) {
    if (launch) {
      velocity = forward() * 5.8f + V3{0, 4.4f, 0};
      pos.y = seaLevel + .30f;
      contact = Contact::Air;
      surfaceKind = SurfaceKind::None;
      tree = -1;
      releaseTime = .5f;
      phase = 0.f;
      flapping = true;
      hopping = false;
      hopTime = 0.f;
      coyoteTimer = 0.f;
      spread = .75f;
      bodyYaw = yaw;
      bodyPitch = pitch = .2f;
      bank = rollRate = pitchRate = bodyPitchRate = 0.f;
      emitPawEvent(2, pos - V3{0, .12f, 0}, {0, 1, 0}, .7f, SurfaceKind::Water,
                   true);
      emitVocal(1);
      return;
    }
    V3 want{};
    if (in.cameraRelative) {
      V3 camFwd{std::sin(in.cameraYaw), 0.f, -std::cos(in.cameraYaw)};
      V3 camRight{std::cos(in.cameraYaw), 0.f, std::sin(in.cameraYaw)};
      V3 raw = camFwd * in.pitch + camRight * in.bank;
      float mag = std::min(1.f, std::hypot(in.pitch, in.bank));
      if (mag > .05f) {
        float targetYaw = std::atan2(raw.x, -raw.z);
        float delta = std::remainder(targetYaw - yaw, 2.f * pi);
        yaw += std::clamp(delta, -3.6f * dt, 3.6f * dt);
        want = forward() * (1.35f * mag * std::max(.25f, std::cos(delta)));
      }
    } else {
      yaw += in.bank * dt * 1.8f;
      want = forward() * (1.35f * std::max(0.f, in.pitch));
    }
    velocity = lerp(velocity, want, 1.f - std::exp(-dt * 4.5f));
    velocity.y = 0.f;
    pos = pos + velocity * dt;
    pos.y = seaLevel + .14f + .02f * std::sin(time * 3.1f);
    bodyYaw +=
        std::remainder(yaw - bodyYaw, 2.f * pi) * (1.f - std::exp(-dt * 8.f));
    frame = BodyFrame::fromYawPitchBank(bodyYaw, .12f, 0.f);
    bank = pitch = 0.f;
    // Shoaling water: the paws find the bed and the animal walks out onto shore.
    float bed = terrainHost.floor
                    ? terrainHost.floor(terrainHost.world, pos.x, pos.z)
                    : outcrop_terrain::meadowGround(pos.x, pos.z);
    if (bed > seaLevel - .10f) {
      pos.y = bed + RestRig::nominalHeight;
      contact = Contact::Ground;
      surfaceKind = SurfaceKind::Ground;
      locomotion.beginLanding(*this, velocity, SurfaceKind::Ground, obstacles);
    }
  }

  void step(Input in, float time, float wind = 1.f,
            const ContactMesh *obstacles = nullptr) {
    if (obstacles && !limbsBound && contact != Contact::Air) {
      limbsBound = true;
      locomotion.resetLimbs(*this, obstacles);
    }
    hasObstacles = obstacles != nullptr;
    bool launch = in.beat && !beatHeld;
    beatHeld = in.beat;
    releaseTime = std::max(0.f, releaseTime - dt);
    lastCatch = std::max(0.f, lastCatch - dt);

    bool startedHop = false;
    if (contact == Contact::Water) {
      swim(in, time, launch, obstacles);
    } else if (contact == Contact::Shelf || contact == Contact::Bark ||
               contact == Contact::Ground) {
      // The wind the ears and the coat stand in.
      air = windAt(pos, time, wind);
      locomotion.stepSurface(*this, in, time, obstacles, launch);
      if (contact == Contact::Air && hopping)
        startedHop = true;
      // Walking into deep Brackwater transitions cleanly into swimming.
      if (contact == Contact::Ground && !terrainHost.floor) {
        float bed = outcrop_terrain::meadowGround(pos.x, pos.z);
        if (bed < seaLevel - .17f && pos.y <= seaLevel + .24f) {
          contact = Contact::Water;
          surfaceKind = SurfaceKind::Water;
          tree = -1;
          velocity = velocity * .4f;
          coil = 0.f;
          mantling = false;
          yaw = bodyYaw;
          emitPawEvent(0, {pos.x, seaLevel, pos.z}, {0, 1, 0}, .5f,
                       SurfaceKind::Water, false);
        }
      }
    } else if (contact == Contact::Air) {
      startedHop = locomotion.handleAirJump(*this, in, time, launch);
    }

    if (contact == Contact::Air) {
      Input flightIn = in;
      if (startedHop) {
        flightIn.beat = false;
        flightIn.hop = false;
      }
      FlightTransition tr = stepFlight(*this, flightIn, time, wind, obstacles);
      if (tr.event == FlightTransition::Event::CaughtBark) {
        locomotion.beginBarkCatch(*this, tr.impactVel, tr.impactPoint,
                                  tr.impactNormal, tr.treeIdx, obstacles);
      } else if (tr.event == FlightTransition::Event::LandedShelf ||
                 tr.event == FlightTransition::Event::LandedGround) {
        locomotion.beginLanding(*this, tr.impactVel, tr.surface, obstacles);
      }
    }

    if (contact == Contact::Air) {
      locomotion.solveAirLimbs(*this, time);
    } else {
      if (contact == Contact::Water)
        locomotion.solveWaterLimbs(*this, time);
      else if (contact == Contact::Boundary)
        locomotion.solveAirLimbs(*this, time);
      flapping = false;
      effort += (0.f - effort) * dt * 9.f;
      stroke = 0.f;
      braking += (0.f - braking) * dt * 7.f;
      wingSweep += (0.f - wingSweep) * dt * 10.f;
      separation += (0.f - separation) * dt * 8.f;
      groundEffect = skimSpray = 0.f;
      load = 0.f;
      gustRoll = 0.f;
      speed = 0.f;
      float catchHold = (contact == Contact::Bark && catchStage < .92f)
                            ? .96f
                            : .96f * ease((lastCatch - .10f) / .22f);
      float spanTarget =
          coil > 0.f ? .57f * ease(coil / coilTime) : catchHold;
      if (contact == Contact::Water)
        spanTarget = .22f;
      // Shaking its coat or balancing on a turn/landing subtly lifts the wings.
      spanTarget = std::max(spanTarget, .13f * rig.life.z);
      spanTarget = std::max(spanTarget, .20f * rig.climbTail.z);
      spread += (spanTarget - spread) * dt * 14.f;
      rig.wingAero = {wingSweep, 0.f, 0.f};
      wingTrim += (0.f - wingTrim) * dt * 10.f;
      tailTurn += (clampUnit(-rig.spine.x * .65f - in.bank * .35f) - tailTurn) *
                  dt * 6.f;
    }

    updateWingtips(*this);
    stepCamera(*this, obstacles);
  }
};

} // namespace cliff_flight
