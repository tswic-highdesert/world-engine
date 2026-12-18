#pragma once
#include "flight_state.hpp"
#include "fauna_audio_cue.hpp"
#include "living_world_audio.hpp"
#include "creek_surface.hpp"
#include <SDL3/SDL.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <ostream>
#include <random>

// The render thread keeps a short queue so pause, restart and wind edits
// respond immediately.
class WindAudio {
  static constexpr int sampleRate = 48000;
  static constexpr int queueFrames = sampleRate / 20;
  static constexpr int frameBytes = 2 * sizeof(float);
  SDL_AudioStream *stream = nullptr;
  bool initialized = false, paused = true;
  std::minstd_rand random{7811};
  float common = 0, left = 0, right = 0, level = 0;

  using Clip = living_audio::Cue;
  living_audio::Mixer bank;

  struct CreekChannel {
    float rush = 0, riffles = 0, body = 0, fast = 0, slow = 0, subLow = 0;
    float bubble = 0, previous = 0, coefficient = 0;
  };
  std::array<CreekChannel, 2> channels{};
  float submerged = 0;
  int handoffRemaining = 0, handoffTotal = 0;
  std::minstd_rand waterRandom{83621};

  static constexpr float tau = 6.2831853f;
  static constexpr float radiansPerHz = tau / sampleRate;

  struct BandPass {
    float low = 0, band = 0;
    float filter(float input, float coefficient, float damping) {
      low += coefficient * band;
      band += coefficient * (input - low - damping * band);
      return damping * band;
    }
  };

  struct PawMaterial {
    float bodyHz, bodyMs, bodyGain;
    float scrapeHz, damping, scrapeMs, scrapeGain;
  };
  struct PawVoice {
    float body = 0, scrape = 0, creak = 0;
    float bodyDecay = 0, scrapeDecay = 0, phase = 0, step = 0;
    float scrapeBand = 0, damping = 0, attack = 0;
    float splash = 0, splashDecay = 0;
    float bubble = 0, bubbleDecay = 0, bubblePhase = 0, bubbleStep = 0,
          bubbleRise = 1.f;
    float panLeft = 0, panRight = 0;
    BandPass grit, splashFilter;
    float strength() const { return body + scrape + creak + splash + bubble; }
  };
  uint32_t seenPawSeq = 0;
  std::array<PawVoice, 2 * cliff_flight::RunnerState::maxEvents> paws{};
  std::minstd_rand pawRandom{19477};

  struct FoleySound {
    // Ground/bark/water running slipstream breeze
    float runBreeze = 0;
    BandPass runAir[2]{};

    // Continuous climbing claw grit & bark/rock scrape
    float climbScrape = 0, rockBlend = 0;
    float climbCreakPhase = 0, climbGrainPhase = 0;
    BandPass climbGrit;

    // Surface-aware braking skid granular slide
    float skid = 0, skidHz = 920.f, skidDamp = 1.15f;
    float skidGrain = 0, skidGrainDecay = .996f;
    BandPass skidFilter, skidPebble;

    // Warm cushioned landing chest thump (220 ms merge cooldown)
    float thump = 0, thumpAttack = 0, thumpPhase = 0, thumpLow = 0;
    float prevImpact = 0;
    int thumpCooldown = 0;

    // Coat-shake ruffle (vocalKind == 5 and rig.life)
    float shake = 0, shakeBurst = 0, shakePan = 0, shakePhase = 0;
    float dropFlick = 0;
    BandPass shakeFur, shakeWing;

    // Rhythmic exertion breathing (r.exertion > 0.25)
    float exertion = 0, breathPhase = 0;
    BandPass breathFilter;

    // Subtle organic creature micro-vocalizations (r.vocalSeq / r.vocalKind)
    uint32_t seenVocalSeq = 0;
    float vocalEnv = 0, vocalDecay = .999f, vocalAttack = 0;
    float vocalPhase = 0, vocalHz = 500.f, vocalHzTarget = 500.f,
          vocalGlide = .001f;
    float vocalToneMix = 0.f, vocalBreathMix = 0.f;
    float vocalFormantHz = 800.f, vocalFormantDamp = .6f;
    float vocalTrillHz = 0.f, vocalTrillPhase = 0.f;
    BandPass vocalFilter;

    // Organic bat/tarsier bio-sonar double-chirp + distant canyon echo tail (vocalKind == 6)
    int sonarSample = -1;
    float sonarPhase1 = 0.f, sonarHz1 = 4500.f, sonarRatio1 = 1.f;
    float sonarPhase2 = 0.f, sonarHz2 = 3600.f, sonarRatio2 = 1.f;
    float sonarEchoPhaseL = 0.f, sonarEchoPhaseR = 0.f, sonarEchoHz = 2200.f;
    float sonarPan = 0.f, sonarJitter = 1.f;
    BandPass sonarEchoL, sonarEchoR;
  } foley;

  void triggerLandingThump(float strength) {
    if (foley.thumpCooldown > 0 || strength <= 0.f)
      return;
    foley.thump = std::clamp(strength, 0.f, 1.f);
    foley.thumpAttack = 0.f;
    foley.thumpPhase = 0.f;
    foley.thumpCooldown = int(.220f * sampleRate);
  }

  void triggerVocal(uint8_t kind, float impact) {
    auto &f = foley;
    float jitter = .95f + .10f * (float(pawRandom()) / float(pawRandom.max()));
    switch (kind) {
    case 1: // Hop / launch breathy chirp
      f.vocalEnv = .085f;
      f.vocalDecay = std::exp(-1000.f / (sampleRate * 58.f));
      f.vocalAttack = 0.f;
      f.vocalPhase = 0.f;
      f.vocalHz = 440.f * jitter;
      f.vocalHzTarget = 790.f * jitter;
      f.vocalGlide = .0016f;
      f.vocalToneMix = .42f;
      f.vocalBreathMix = .68f;
      f.vocalFormantHz = 1280.f * jitter;
      f.vocalFormantDamp = .48f;
      f.vocalTrillHz = 0.f;
      f.vocalTrillPhase = 0.f;
      break;
    case 2: // Catch effort exhale
      f.vocalEnv = .080f;
      f.vocalDecay = std::exp(-1000.f / (sampleRate * 82.f));
      f.vocalAttack = 0.f;
      f.vocalPhase = 0.f;
      f.vocalHz = 205.f * jitter;
      f.vocalHzTarget = 135.f * jitter;
      f.vocalGlide = .0010f;
      f.vocalToneMix = .24f;
      f.vocalBreathMix = .85f;
      f.vocalFormantHz = 490.f * jitter;
      f.vocalFormantDamp = .68f;
      f.vocalTrillHz = 0.f;
      f.vocalTrillPhase = 0.f;
      break;
    case 3: // Soft curious idle chitter / trill
      f.vocalEnv = .065f;
      f.vocalDecay = std::exp(-1000.f / (sampleRate * 135.f));
      f.vocalAttack = 0.f;
      f.vocalPhase = 0.f;
      f.vocalHz = 690.f * jitter;
      f.vocalHzTarget = 940.f * jitter;
      f.vocalGlide = .00065f;
      f.vocalToneMix = .55f;
      f.vocalBreathMix = .45f;
      f.vocalFormantHz = 1480.f * jitter;
      f.vocalFormantDamp = .42f;
      f.vocalTrillHz = 26.f * jitter;
      f.vocalTrillPhase = 0.f;
      break;
    case 4: // Landing cushion exhale / thump
      triggerLandingThump(std::max(.45f, impact));
      f.vocalEnv = .070f;
      f.vocalDecay = std::exp(-1000.f / (sampleRate * 72.f));
      f.vocalAttack = 0.f;
      f.vocalPhase = 0.f;
      f.vocalHz = 175.f * jitter;
      f.vocalHzTarget = 115.f * jitter;
      f.vocalGlide = .0012f;
      f.vocalToneMix = .18f;
      f.vocalBreathMix = .88f;
      f.vocalFormantHz = 390.f * jitter;
      f.vocalFormantDamp = .72f;
      f.vocalTrillHz = 0.f;
      f.vocalTrillPhase = 0.f;
      break;
    case 5: // Coat-shake ruffle
      f.shakeBurst = std::max(f.shakeBurst, .88f);
      break;
    case 6: { // Organic bat/tarsier bio-sonar double-chirp + canyon echo
      float sJit = .97f + .06f * (float(pawRandom()) / float(pawRandom.max()));
      f.sonarSample = 0;
      f.sonarJitter = sJit;
      f.sonarPhase1 = 0.f;
      f.sonarHz1 = 4500.f * sJit;
      f.sonarRatio1 = std::pow(1900.f / 4500.f, 1.f / (.028f * sampleRate));
      f.sonarPhase2 = 0.f;
      f.sonarHz2 = 3600.f * sJit;
      f.sonarRatio2 = std::pow(1650.f / 3600.f, 1.f / (.022f * sampleRate));
      f.sonarEchoPhaseL = 0.f;
      f.sonarEchoPhaseR = 1.15f;
      f.sonarEchoHz = 2200.f * sJit;
      f.sonarPan =
          (float(pawRandom()) / float(pawRandom.max()) < .5f ? -1.f : 1.f) *
          .18f;
      f.sonarEchoL = {};
      f.sonarEchoR = {};
      break;
    }
    default:
      break;
    }
  }

  void collectFoley(const cliff_flight::RunnerState &r) {
    auto &f = foley;
    if (r.vocalSeq != f.seenVocalSeq) {
      f.seenVocalSeq = r.vocalSeq;
      triggerVocal(r.vocalKind, r.impact);
    }
    if (r.impact > .18f && r.impact > f.prevImpact + .08f)
      triggerLandingThump(r.impact);
    f.prevImpact = r.impact;
  }

  static float runnerDistance(const cliff_flight::RunnerState &runner,
                              const V3 &point) {
    if (dot(runner.eye, runner.eye) <= 1e-6f)
      return 0.f;
    V3 d = point - runner.eye;
    float dist = std::sqrt(std::max(0.f, dot(d, d)));
    return std::isfinite(dist) ? std::clamp(dist, 0.f, 40.f) : 0.f;
  }

  void strike(const cliff_flight::PawEvent &event,
              const cliff_flight::RunnerState &runner) {
    using cliff_flight::SurfaceKind;
    if (event.impulse <= 0)
      return;
    using cliff_flight::PawCover;
    Clip clip = Clip::Count;
    switch (event.cover) {
    case PawCover::Splash: clip = Clip::Splash; break;
    case PawCover::Snow: clip = Clip::Snow; break;
    case PawCover::Mud: clip = Clip::Mud; break;
    case PawCover::Scree: clip = Clip::Scree; break;
    case PawCover::Basalt: clip = Clip::Basalt; break;
    case PawCover::LeafLitter: clip = Clip::Bark; break;
    case PawCover::Bare:
      switch (event.surface) {
      case SurfaceKind::Shelf: // The runner perches on a cut stump.
      case SurfaceKind::Bark: clip = Clip::Bark; break;
      case SurfaceKind::Rock: clip = Clip::Scree; break;
      case SurfaceKind::Water: clip = Clip::Splash; break;
      default: break;
      }
      break;
    }
    int limb = std::clamp(event.limb, 0, 3);
    float limbPan = limb % 2 ? .34f : -.34f;
    float distance = runnerDistance(runner, event.worldPos);
    float pan = limbPan;
    if (distance > .25f) {
      V3 offset = event.worldPos - runner.eye;
      float worldPan = std::clamp(dot(offset, runner.right()) / distance, -1.f, 1.f);
      pan = std::clamp(.55f * worldPan + .45f * limbPan, -1.f, 1.f);
    }
    if (bank.has(clip)) {
      constexpr float limbPitch[] = {1.06f, 1.02f, .95f, .91f};
      float velWeight =
          std::clamp(.72f + .36f * (runner.groundSpeed / 8.f), .72f, 1.15f);
      if (event.isRelease)
        velWeight *= 1.08f;
      float pitchScale = limbPitch[limb] * (event.isRelease ? 1.04f : 1.f);
      float baseGain = .58f;
      if (clip == Clip::Basalt)
        baseGain = .36f;
      else if (event.cover == PawCover::LeafLitter) {
        baseGain = .24f;
        pitchScale *= 1.20f;
      }
      bank.play(clip, distance, pan,
                std::min(1.f, baseGain * event.impulse * velWeight), pitchScale);
      if (!event.isRelease && event.impulse > .55f && clip != Clip::Splash)
        triggerLandingThump(event.impulse * .78f / (1.f + distance / 3.f));
      if (event.cover != PawCover::LeafLitter)
        return;
    }
    auto surface = event.surface;
    if (event.cover == PawCover::Splash)
      surface = SurfaceKind::Water;
    else if (event.cover == PawCover::Mud || event.cover == PawCover::LeafLitter)
      surface = SurfaceKind::Ground;
    PawMaterial material;
    switch (surface) {
    case SurfaceKind::Bark:
      material = {137, 39, .26f, 2470, .65f, 28, .36f};
      break;
    case SurfaceKind::Shelf:
      material = {117, 47, .22f, 1390, 1.1f, 34, .18f};
      break;
    case SurfaceKind::Ground:
      material = {91, 30, .21f, 780, 1.4f, 45, .14f};
      break;
    case SurfaceKind::Rock:
      material = {296, 17, .23f, 4650, .82f, 10, .33f};
      break;
    case SurfaceKind::Water:
      material = {155, 22, .20f, 2150, 1.05f, 42, .26f};
      break;
    default:
      return;
    }
    if (event.cover == PawCover::Snow)
      material = {75, 35, .11f, 2100, 1.4f, 55, .24f};
    if (event.cover == PawCover::Scree)
      material = {192, 23, .16f, 3400, .85f, 42, .30f};
    if (event.cover == PawCover::LeafLitter)
      material = {105, 18, .05f, 3150, .92f, 52, .24f};
    // Keep a full ring's worth of attacks plus tails from the preceding batch.
    auto &v = *std::min_element(paws.begin(), paws.end(),
                                [](const auto &a, const auto &b) {
                                  return a.strength() < b.strength();
                                });
    v = {};
    constexpr float limbPitch[] = {1.10f, 1.04f, .94f, .88f};
    float variation = .97f + .06f * float(pawRandom()) / float(pawRandom.max());
    float distAtten = 1.f / (1.f + distance / 3.f);
    v.step = radiansPerHz * material.bodyHz * limbPitch[limb] * variation;
    v.body = event.impulse * material.bodyGain * distAtten;
    v.scrape = event.impulse * material.scrapeGain * distAtten;
    v.creak = surface == SurfaceKind::Bark && event.isRelease
                  ? .22f * event.impulse * distAtten
                  : 0.f;
    v.bodyDecay = std::exp(-1000.f / (sampleRate * material.bodyMs));
    v.scrapeDecay = std::exp(-1000.f / (sampleRate * material.scrapeMs));
    v.scrapeBand = 2.f * std::sin(.5f * radiansPerHz * material.scrapeHz);
    v.damping = material.damping;
    if (surface == SurfaceKind::Water) {
      // Crisp wet slap + aerated splash wash + rising-pitch Minnaert bubble chirp.
      float launchBoost = event.isRelease ? 1.35f : 1.f;
      v.splash = event.impulse * .34f * launchBoost * distAtten;
      v.splashDecay =
          std::exp(-1000.f / (sampleRate * (event.isRelease ? 145.f : 95.f)));
      v.bubble = event.impulse * (event.isRelease ? .24f : .18f) * distAtten;
      v.bubbleDecay =
          std::exp(-1000.f / (sampleRate * (event.isRelease ? 62.f : 44.f)));
      float bubbleHz =
          (420.f + 220.f * (float(pawRandom()) / float(pawRandom.max()))) *
          limbPitch[limb] * variation;
      v.bubbleStep = radiansPerHz * bubbleHz;
      v.bubbleRise = event.isRelease ? 1.00032f : 1.00026f;
    } else if (!event.isRelease && event.impulse > .55f &&
               event.cover != PawCover::LeafLitter) {
      triggerLandingThump(event.impulse * .78f * distAtten);
    }
    v.panLeft = std::sqrt(.5f * (1.f - pan));
    v.panRight = std::sqrt(.5f * (1.f + pan));
  }

  void collectPaws(const cliff_flight::RunnerState &runner) {
    uint32_t count = runner.pawEventCount;
    uint32_t pending = std::min<uint32_t>(count - seenPawSeq, runner.maxEvents);
    std::array<const cliff_flight::PawEvent *, cliff_flight::RunnerState::maxEvents>
        batch{};
    std::size_t n = 0;
    for (; pending > 0; --pending) {
      uint32_t seq = count - pending + 1;
      const auto &event = runner.pawEvents[(seq - 1) % runner.maxEvents];
      if (event.seq == seq)
        batch[n++] = &event;
    }
    // Prioritize strongest impulse within a single tick (e.g. hindpaw push-off
    // on simultaneous 4-paw takeoff) before anti-machine-gun cooldown latches.
    for (std::size_t i = 1; i < n; ++i) {
      const cliff_flight::PawEvent *key = batch[i];
      std::size_t j = i;
      while (j > 0 &&
             (key->impulse > batch[j - 1]->impulse ||
              (key->impulse == batch[j - 1]->impulse &&
               key->seq < batch[j - 1]->seq))) {
        batch[j] = batch[j - 1];
        --j;
      }
      batch[j] = key;
    }
    for (std::size_t i = 0; i < n; ++i)
      strike(*batch[i], runner);
    seenPawSeq = count;
  }

  void mixPaws(float (&ambient)[2]) {
    for (auto &v : paws) {
      if (v.strength() < .0001f)
        continue;
      float n = 2.f * float(pawRandom()) / float(pawRandom.max()) - 1.f;
      v.phase += v.step;
      v.attack += .055f * (1.f - v.attack);
      float hit = v.body * std::sin(v.phase) +
                  v.scrape * v.grit.filter(n, v.scrapeBand, v.damping);
      if (v.creak > 0.f) {
        // The wood flexes below the knock, with an uneven stick-slip harmonic.
        hit += v.creak *
               std::sin(.49f * v.phase + .50f * std::sin(.92f * v.phase));
        v.creak *= .99972f; // 74 ms
      }
      if (v.splash > .0001f) {
        hit += v.splash *
               (v.splashFilter.filter(n, radiansPerHz * 980.f, 1.15f) + .20f * n);
        v.splash *= v.splashDecay;
      }
      if (v.bubble > .0001f) {
        v.bubblePhase += v.bubbleStep;
        if (v.bubblePhase >= tau)
          v.bubblePhase -= tau;
        v.bubbleStep =
            std::min(v.bubbleStep * v.bubbleRise, radiansPerHz * 2600.f);
        hit += v.bubble * std::sin(v.bubblePhase);
        v.bubble *= v.bubbleDecay;
      }
      ambient[0] += v.panLeft * v.attack * hit;
      ambient[1] += v.panRight * v.attack * hit;
      v.body *= v.bodyDecay;
      v.scrape *= v.scrapeDecay;
    }
  }

  struct WingSound {
    float slip = 0, dive = 0, sail = 0, bank = 0, beat = 0, stall = 0,
          spray = 0;
    float prevSpread = -1, fold = 0, prevStroke = 0, thump = 0;
    bool sweeping = false, contactInit = false, takeoffTriggered = false;
    cliff_flight::Contact prevContact = cliff_flight::Contact::Shelf;
    float beatPhase = 0, flutterPhase = 0, foldPhase = 0;
    float sprayLow[2]{};
    BandPass whistle, membrane, whoosh;
  } wing;

  static float oscillate(float &phase, float hz) {
    phase += radiansPerHz * hz;
    if (phase >= tau)
      phase -= tau;
    return std::sin(phase);
  }

  // A rising stroke or takeoff transition triggers immediately. A sharp, fast
  // change of span or a dive triggers a pass and rearms once settled.
  void collectWings(const cliff_flight::RunnerState &r) {
    auto &w = wing;
    if (w.prevSpread < 0.f)
      w.prevSpread = r.spread;
    float wingDist = runnerDistance(r, r.pos);
    float stroke = std::clamp(r.stroke, 0.f, 1.f);
    bool takeoffEdge = w.contactInit &&
                       w.prevContact != cliff_flight::Contact::Air &&
                       r.contact == cliff_flight::Contact::Air &&
                       (r.flapping || r.releaseTime > .25f || r.spread > .35f);
    if (takeoffEdge) {
      float effort = std::max(r.effort, .45f);
      if (bank.has(Clip::Wingbeat))
        bank.play(Clip::Wingbeat, wingDist, .22f * r.bank,
                  std::min(1.f, .38f + .26f * effort), .96f + .08f * effort);
      else {
        w.thump = 1.f;
        w.beatPhase = 0.f;
      }
      w.takeoffTriggered = true;
    } else if (stroke > .12f && w.prevStroke <= .12f && !w.takeoffTriggered) {
      if (bank.has(Clip::Wingbeat))
        bank.play(Clip::Wingbeat, wingDist, .22f * r.bank,
                  std::min(1.f, .32f + .22f * r.effort), .95f + .10f * r.effort);
      else {
        w.thump = 1.f;
        w.beatPhase = 0.f;
      }
    }
    if (stroke <= .08f || (stroke < w.prevStroke && stroke < .25f))
      w.takeoffTriggered = false;
    w.prevStroke = stroke;
    w.prevContact = r.contact;
    w.contactInit = true;
    float sweep = r.contact == cliff_flight::Contact::Air
                      ? std::clamp(r.speed / 12.f, 0.f, 1.f) *
                            std::max({r.wingSweep, 2.8f * std::abs(r.spread - w.prevSpread),
                                      std::abs(r.bank) * .85f})
                      : 0.f;
    if (!w.sweeping && sweep > .56f) {
      float speedWeight = std::clamp(.82f + .26f * (r.speed / 16.f), .82f, 1.15f);
      bank.play(Clip::Swoosh, wingDist, .55f * r.bank,
                std::min(1.f, .46f * speedWeight), .94f + .12f * std::min(1.f, r.speed / 18.f));
      w.sweeping = true;
    } else if (sweep < .30f) {
      w.sweeping = false;
    }
  }

  void mixWings(float (&ambient)[2], const float (&white)[2],
                const cliff_flight::RunnerState &r) {
    auto &w = wing;
    w.slip += .0008f * (std::clamp(r.speed / 14.f, 0.f, 1.8f) - w.slip);
    float tuck = std::clamp((r.wingSweep - .1f) / .9f, 0.f, 1.f);
    w.dive += .0009f * (tuck * std::min(1.f, .75f * w.slip) - w.dive);
    float tension = std::max(0.f, r.load - 1.f) + .55f * std::abs(r.bank) +
                    .85f * r.braking;
    w.sail += .0009f * (std::clamp(tension, 0.f, 2.f) - w.sail);
    w.bank += .001f * (std::clamp(r.bank + r.gustRoll, -1.f, 1.f) - w.bank);
    float air = .5f * (white[0] + white[1]);
    // Narrow-band turbulent air keeps the dive whistle breathy as its pitch
    // rises.
    float whistle =
        w.whistle.filter(air, radiansPerHz * (590.f + 1610.f * w.dive), .13f);
    float sail =
        w.membrane.filter(air, radiansPerHz * (175.f + 95.f * w.sail), .45f);

    float stroke = std::clamp(r.stroke, 0.f, 1.f);
    w.beat += .003f * (stroke - w.beat);
    w.thump *=
        .99968f; // 65 ms chest resonance, independent of the longer sail sweep
    float chest = oscillate(w.beatPhase, 50.f + 35.f * w.thump);
    float whoosh =
        w.whoosh.filter(air, radiansPerHz * (250.f + 970.f * w.beat), .9f);
    float beat = .32f * w.beat * w.thump * chest +
                 w.beat * w.beat * (.77f * whoosh + .56f * common);

    if (bank.has(Clip::Wingbeat))
      beat = 0.f;

    // Compare span to a 40 ms follower. The lag measures motion in either
    // direction.
    float spanDelta = r.spread - w.prevSpread;
    w.prevSpread += .00052f * spanDelta;
    float motion = std::clamp(3.4f * (std::abs(spanDelta) - .035f), 0.f, 1.f);
    if (w.sweeping && bank.has(Clip::Swoosh))
      motion = 0.f;
    w.fold += .002f * (motion - w.fold);
    float folds = .64f + .36f * oscillate(w.foldPhase,
                                          37.f + 49.f * w.fold + 16.f * common);

    w.stall +=
        .0012f * (std::clamp((r.separation - .15f) / .85f, 0.f, 1.f) - w.stall);
    float flutter = .5f + .5f * oscillate(w.flutterPhase, 18.f + 8.f * w.stall);
    float buffet = w.stall * (.12f + 1.25f * flutter * flutter);
    w.spray +=
        .001f * (std::clamp((r.skimSpray - .02f) / .98f, 0.f, 1.f) - w.spray);
    for (int ear = 0; ear < 2; ++ear) {
      float high = ear ? right : left;
      float pan = ear ? w.bank : -w.bank;
      w.sprayLow[ear] += .36f * (white[ear] - w.sprayLow[ear]);
      float hiss =
          (white[ear] - w.sprayLow[ear]) * (.24f + .36f * std::abs(high));
      ambient[ear] +=
          w.slip * (.76f * common + .12f * high) + 1.7f * w.dive * whistle +
          w.sail * (1.f + .32f * pan) * (.93f * sail + .31f * high) + beat +
          w.fold * folds * (.95f * high + .12f * white[ear]) +
          buffet * (high + .42f * common) + w.spray * hiss;
    }
  }

  void mixFoley(float (&ambient)[2], const float (&white)[2],
                const cliff_flight::RunnerState &r) {
    using cliff_flight::Contact;
    using cliff_flight::SurfaceKind;
    auto &f = foley;
    float air = .5f * (white[0] + white[1]);

    // Running slipstream breeze (non-airground speed above 1.2 m/s).
    float runTarget = r.contact != Contact::Air
                          ? std::clamp((r.groundSpeed - 1.2f) / 7.5f, 0.f, 1.f)
                          : 0.f;
    f.runBreeze += .0009f * (runTarget - f.runBreeze);
    if (f.runBreeze > .0005f) {
      float rushBand = radiansPerHz * (330.f + 430.f * f.runBreeze);
      for (int ear = 0; ear < 2; ++ear) {
        float high = ear ? right : left;
        float earRush = f.runAir[ear].filter(white[ear], rushBand, 1.15f);
        ambient[ear] +=
            f.runBreeze * (.12f * earRush + .055f * common + .045f * high);
      }
    }

    // Continuous climbing claw grit & bark/rock scrape.
    bool onClimb = r.contact == Contact::Bark || r.climbing > .04f ||
                   r.climbSlide > .01f;
    float climbTarget =
        onClimb ? std::clamp(r.climbSlide +
                                 .16f * r.climbing *
                                     std::clamp(r.groundSpeed / 3.2f, 0.f, 1.f),
                             0.f, 1.f)
                : 0.f;
    f.climbScrape += .0025f * (climbTarget - f.climbScrape);
    float rockTarget = r.surfaceKind == SurfaceKind::Rock ? 1.f : 0.f;
    f.rockBlend += .004f * (rockTarget - f.rockBlend);
    if (f.climbScrape > .0005f) {
      float gritHz = 2050.f + 2250.f * f.rockBlend + 550.f * f.climbScrape;
      float gritDamp = .78f - .24f * f.rockBlend;
      float grainMod =
          .55f + .45f * oscillate(f.climbGrainPhase, 21.f + 28.f * f.climbScrape);
      float grit =
          f.climbGrit.filter(air, radiansPerHz * gritHz, gritDamp) * grainMod;
      float creak = 0.f;
      if (f.rockBlend < .98f) {
        oscillate(f.climbCreakPhase, 108.f + 36.f * f.climbScrape);
        creak = (1.f - f.rockBlend) * .055f *
                std::sin(f.climbCreakPhase +
                         .52f * std::sin(1.75f * f.climbCreakPhase)) *
                grainMod;
      }
      float climbSig =
          f.climbScrape * ((.15f + .06f * f.rockBlend) * grit + creak);
      float pan = .24f * std::sin(r.climbPhase * 2.f);
      ambient[0] += climbSig * (1.f - pan);
      ambient[1] += climbSig * (1.f + pan);
    }

    // Surface-aware braking skid gravel/earth granular slide.
    float skidTarget = (r.contact != Contact::Air && r.contact != Contact::Water)
                           ? std::clamp(r.skidAmount, 0.f, 1.f)
                           : 0.f;
    f.skid += .003f * (skidTarget - f.skid);
    if (f.skid > .0005f) {
      float targetHz = 880.f, targetDamp = 1.15f;
      if (r.surfaceKind == SurfaceKind::Rock) {
        targetHz = 2750.f;
        targetDamp = .76f;
      } else if (r.surfaceKind == SurfaceKind::Bark) {
        targetHz = 1650.f;
        targetDamp = .92f;
      } else if (r.surfaceKind == SurfaceKind::Shelf) {
        targetHz = 1220.f;
        targetDamp = 1.05f;
      }
      f.skidHz += .004f * (targetHz - f.skidHz);
      f.skidDamp += .004f * (targetDamp - f.skidDamp);
      if (float(pawRandom()) / float(pawRandom.max()) <
          (18.f + 65.f * f.skid) / sampleRate)
        f.skidGrain = .5f + .5f * (float(pawRandom()) / float(pawRandom.max()));
      f.skidGrain *= f.skidGrainDecay;
      float wash = f.skidFilter.filter(air, radiansPerHz * f.skidHz, f.skidDamp);
      float pebbleHz = std::min(5800.f, f.skidHz * 1.85f + 900.f);
      float pebble = f.skidPebble.filter(air, radiansPerHz * pebbleHz, .68f);
      float slide = f.skid * (.16f * wash + .14f * f.skidGrain * pebble);
      ambient[0] += slide * (1.f + .16f * left);
      ambient[1] += slide * (1.f + .16f * right);
    }

    // Warm cushioned landing chest thump (with 220 ms merge cooldown).
    if (f.thumpCooldown > 0)
      --f.thumpCooldown;
    if (f.thump > .0002f) {
      f.thumpAttack += .014f * (1.f - f.thumpAttack);
      float thumpHz = 44.f + 46.f * f.thump;
      float chest = oscillate(f.thumpPhase, thumpHz);
      f.thumpLow += .022f * (air - f.thumpLow);
      float bodyThud = f.thump * f.thumpAttack * (.24f * chest + .14f * f.thumpLow);
      ambient[0] += bodyThud;
      ambient[1] += bodyThud;
      f.thump *= .999755f; // ~85 ms decay
    }

    // Coat-shake ruffle (vocalKind == 5 and rig.life.x with L/R spine-twist pan).
    float lifeShake = std::clamp(r.rig.life.x, 0.f, 1.f);
    float shakeTarget = std::max(lifeShake, f.shakeBurst);
    f.shake += .004f * (shakeTarget - f.shake);
    f.shakeBurst *= .999935f;
    if (f.shake > .0008f) {
      float targetPan = lifeShake > .01f ? std::sin(r.rig.life.y)
                                         : oscillate(f.shakePhase, 10.5f);
      f.shakePan += .010f * (targetPan - f.shakePan);
      float whip = .45f + .55f * std::abs(f.shakePan);
      float furRustle =
          f.shakeFur.filter(air, radiansPerHz * (2150.f + 950.f * whip), .85f);
      float wingLift = .45f + .55f * std::clamp(r.rig.life.z, 0.f, 1.f);
      float wingFlap =
          f.shakeWing.filter(air, radiansPerHz * (360.f + 240.f * whip), .65f) *
          wingLift;
      if (r.wetLevel > .15f &&
          float(pawRandom()) / float(pawRandom.max()) <
              (28.f * r.wetLevel * f.shake) / sampleRate)
        f.dropFlick = .4f + .6f * r.wetLevel;
      f.dropFlick *= .993f;
      float ruffle = f.shake * (.22f * whip * furRustle + .16f * wingFlap +
                                .06f * f.dropFlick * air);
      ambient[0] += ruffle * (1.f - .44f * f.shakePan);
      ambient[1] += ruffle * (1.f + .44f * f.shakePan);
    }

    // Subtle rhythmic exertion breathing (1.1..2.6 Hz when r.exertion > 0.25).
    float exTarget = std::clamp((r.exertion - .25f) / .75f, 0.f, 1.f);
    f.exertion += .0004f * (exTarget - f.exertion);
    if (f.exertion > .001f) {
      float breathHz = 1.1f + 1.5f * f.exertion;
      f.breathPhase += radiansPerHz * breathHz;
      if (f.breathPhase >= tau)
        f.breathPhase -= tau;
      float u = f.breathPhase / tau;
      float env = 0.f, centerHz = 820.f;
      if (u < .42f) {
        env = .65f * std::sin(3.14159265f * (u / .42f));
        centerHz = 1140.f + 160.f * f.exertion;
      } else if (u > .48f && u < .92f) {
        env = std::sin(3.14159265f * ((u - .48f) / .44f));
        centerHz = 760.f + 120.f * f.exertion;
      }
      if (env > .001f) {
        float breath =
            f.breathFilter.filter(air, radiansPerHz * centerHz, .58f) * env *
            f.exertion * .058f;
        ambient[0] += breath;
        ambient[1] += breath;
      }
    }

    // Subtle organic creature micro-vocalizations.
    if (f.vocalEnv > .0002f) {
      f.vocalAttack += .0065f * (1.f - f.vocalAttack);
      f.vocalHz += f.vocalGlide * (f.vocalHzTarget - f.vocalHz);
      float tone = oscillate(f.vocalPhase, f.vocalHz) +
                   .22f * std::sin(2.f * f.vocalPhase);
      float breath = f.vocalFilter.filter(
          air, radiansPerHz * f.vocalFormantHz, f.vocalFormantDamp);
      float trill = 1.f;
      if (f.vocalTrillHz > 0.f)
        trill = .35f +
                .65f * (.5f + .5f * oscillate(f.vocalTrillPhase, f.vocalTrillHz));
      float voice = f.vocalEnv * f.vocalAttack * trill *
                    (f.vocalToneMix * tone + f.vocalBreathMix * breath);
      ambient[0] += voice;
      ambient[1] += voice;
      f.vocalEnv *= f.vocalDecay;
    }

    // Organic bat/tarsier bio-sonar double-chirp + distant airy canyon echo tail.
    if (f.sonarSample >= 0) {
      constexpr int primaryDur = int(.028f * sampleRate);
      constexpr int secondStart = int(.036f * sampleRate);
      constexpr int secondDur = int(.022f * sampleRate);
      constexpr int echoStart = int(.155f * sampleRate);
      constexpr int echoDur = int(.240f * sampleRate);
      constexpr int echoSkew = int(.006f * sampleRate);
      constexpr int echoSpan = echoDur - echoSkew;
      constexpr int totalDur = echoStart + echoDur;
      const int s = f.sonarSample;

      if (s < primaryDur) {
        float u = float(s) / float(primaryDur);
        float env = .5f * (1.f - std::cos(tau * u));
        float tone = oscillate(f.sonarPhase1, f.sonarHz1) +
                     .16f * std::sin(2.f * f.sonarPhase1);
        f.sonarHz1 *= f.sonarRatio1;
        float sig = .058f * env * tone;
        ambient[0] += sig * (1.f - .08f * f.sonarPan);
        ambient[1] += sig * (1.f + .08f * f.sonarPan);
      } else if (s >= secondStart && s < secondStart + secondDur) {
        float u = float(s - secondStart) / float(secondDur);
        float env = .5f * (1.f - std::cos(tau * u));
        float tone = oscillate(f.sonarPhase2, f.sonarHz2) +
                     .13f * std::sin(2.f * f.sonarPhase2);
        f.sonarHz2 *= f.sonarRatio2;
        float sig = (.058f * .55f) * env * tone;
        ambient[0] += sig * (1.f + .18f * f.sonarPan);
        ambient[1] += sig * (1.f - .18f * f.sonarPan);
      }

      if (s >= echoStart && s < totalDur) {
        f.sonarEchoHz += .00018f * (1820.f * f.sonarJitter - f.sonarEchoHz);
        float shimmerL = oscillate(f.sonarEchoPhaseL, f.sonarEchoHz * .97f);
        float shimmerR = oscillate(f.sonarEchoPhaseR, f.sonarEchoHz * 1.03f);
        float coeffL = 2.f * std::sin(.5f * radiansPerHz * (2035.f * f.sonarJitter));
        float coeffR = 2.f * std::sin(.5f * radiansPerHz * (2165.f * f.sonarJitter));
        float filtL = f.sonarEchoL.filter(.78f * white[0] + .28f * shimmerL,
                                          coeffL, .36f);
        float filtR = f.sonarEchoR.filter(.78f * white[1] + .28f * shimmerR,
                                          coeffR, .36f);
        int startL = f.sonarPan < 0.f ? echoStart : echoStart + echoSkew;
        int startR = f.sonarPan < 0.f ? echoStart + echoSkew : echoStart;
        auto echoEnv = [](int rel) {
          if (rel < 0 || rel >= echoSpan)
            return 0.f;
          float u = float(rel) / float(echoSpan);
          float rise = std::min(1.f, u / .09f);
          return rise * (1.f - u) * std::exp(-2.8f * u);
        };
        float envL = echoEnv(s - startL);
        float envR = echoEnv(s - startR);
        ambient[0] += .026f * envL * (filtL + .20f * filtR);
        ambient[1] += .026f * envR * (filtR + .20f * filtL);
      }

      if (++f.sonarSample >= totalDur)
        f.sonarSample = -1;
    }
  }

  struct WildlifeVoice {
    float cycle = 0, phase = 0, overtone = 0, variation = .5f;
    planet::FaunaAudioCue::Stereo gain{};
    int untilCall = -1;
    bool sounding = false;
  };
  std::array<WildlifeVoice, planet::FaunaAudioCue::Count> wildlife{};
  std::minstd_rand wildlifeRandom{731};
  int wildlifeGlobalGap = 0;
  void collectWildlife(const planet::FaunaAudioCue &cue, int frames) {
    using Cue = planet::FaunaAudioCue;
    static constexpr Clip clips[]{Clip::Count, Clip::Strider, Clip::Hound, Clip::Chitin,
                                  Clip::Raptor, Clip::Leviathan, Clip::Chorus};
    static constexpr float spacing[]{0.f, 11.f, 5.f, 4.f, 12.f, 19.f, 7.f};
    auto randomUnit = [this] { return float(wildlifeRandom()) / float(wildlifeRandom.max()); };
    wildlifeGlobalGap = std::max(0, wildlifeGlobalGap - frames);
    for (int k = Cue::Strider; k < Cue::Count; ++k) {
      auto &v = wildlife[k];
      const auto &source = cue.sources[k];
      bool audible = source.heardLevel > .0001f;
      if (v.untilCall < 0 && audible)
        v.untilCall = int(sampleRate * (.035f + .34f * randomUnit()));
      if (v.untilCall < 0)
        continue;
      v.untilCall -= frames;
      if (v.untilCall > 0)
        continue;
      if (!audible) {
        v.untilCall = -1;
        continue;
      }
      // Keep realistic quiet intervals between distinct species calls so nearby
      // activity stays locatable rather than piling up simultaneously.
      if (wildlifeGlobalGap > 0) {
        v.untilCall = wildlifeGlobalGap + int(sampleRate * (.18f + .32f * randomUnit()));
        continue;
      }
      if (bank.has(clips[k])) {
        bank.play(clips[k], source.distanceMetres, source.pan, .65f * source.gain);
      } else {
        v.cycle = v.phase = v.overtone = 0.f;
        v.sounding = true;
        v.gain = cue.gains[k];
      }
      v.variation = randomUnit();
      v.untilCall += int(sampleRate * spacing[k] * (.7f + .85f * randomUnit()));
      wildlifeGlobalGap = int(sampleRate * (.70f + .55f * randomUnit()));
    }
  }
  void mixWildlife(float (&out)[2], const planet::FaunaAudioCue &cue,
                   float noise) {
    using Cue = planet::FaunaAudioCue;
    constexpr float rates[]{2.1f, .19f, 1.9f, 4.1f, .31f, .085f, 2.45f};
    for (int k = 0; k < Cue::Count; ++k) {
      auto &v = wildlife[k];
      if (k == Cue::Steps) {
        for (int ear = 0; ear < 2; ++ear)
          v.gain[ear] += .003f * (cue.gains[k][ear] - v.gain[ear]);
        if (std::max(v.gain[0], v.gain[1]) < .00001f)
          continue;
      } else if (!v.sounding) {
        continue;
      }
      float rate = (k == Cue::Steps ? 1.4f + 2.7f * cue.strideRate : rates[k]) *
                   (.80f + .4f * v.variation);
      v.cycle += rate / sampleRate;
      if (v.cycle >= 1.f) {
        if (k != Cue::Steps) {
          v.sounding = false;
          continue;
        }
        v.cycle -= 1.f;
        v.variation = float(wildlifeRandom()) / float(wildlifeRandom.max());
      }
      float t = v.cycle, x = 0;
      // A 2 ms rise on each percussive onset keeps transients click-free.
      auto onset = [rate](float since) {
        return std::min(1.f, since / rate * 500.f);
      };
      switch (k) {
      case Cue::Steps: { // Paired hoof impact and trailing grass swish.
        float beat = t < .28f ? t : t - .28f;
        x = onset(beat) *
            (.20f * std::exp(-24.f * beat) *
                 oscillate(v.phase, 60.f + 45.f * std::exp(-36.f * beat)) +
             .066f * std::exp(-9.f * beat) * noise);
        break;
      }
      case Cue::Strider: {
        float breath = std::sin(3.14159f * std::min(1.f, t * 3.1f));
        float hz = 91.f + 22.f * breath + 7.f * v.variation;
        x = breath * breath *
            (.12f * oscillate(v.phase, hz) +
             .046f * oscillate(v.overtone, 2.03f * hz));
        break;
      }
      case Cue::Hound:
        x = .16f * onset(t) * std::exp(-8.f * t) *
            (oscillate(v.phase, 260.f + 340.f * std::exp(-13.f * t)) +
             .27f * noise);
        break;
      case Cue::Chitin:
        x = .135f * onset(t) *
            std::exp(-67.f * std::min(t, std::abs(t - .16f))) *
            (.7f * noise + .3f * oscillate(v.phase, 2380.f));
        break;
      case Cue::Raptor: {
        float sweep = std::sin(3.14159f * std::min(1.f, t * 3.2f));
        x = .13f * sweep * sweep *
            oscillate(v.phase, 810.f + 620.f * sweep + 55.f * v.variation);
        break;
      }
      case Cue::Leviathan: {
        float swell = std::sin(3.14159f * std::min(1.f, t * 1.45f));
        float hz = 46.f + 22.f * swell;
        x = swell * (.20f * oscillate(v.phase, hz) +
                     .086f * oscillate(v.overtone, 2.49f * hz));
        break;
      }
      case Cue::Chorus: {
        float chirp = .5f + .5f * std::sin(37.7f * t);
        x = std::sin(3.14159f * t) * .067f * chirp * chirp *
                oscillate(v.phase, 2820.f + 340.f * v.variation) +
            .085f * onset(t) * std::exp(-10.f * t) *
                oscillate(v.overtone, 215.f + 98.f * std::exp(-6.f * t));
        break;
      }
      }
      for (int ear = 0; ear < 2; ++ear)
        out[ear] += v.gain[ear] * x;
    }
  }

  enum HabitatLayer { Jungle, Rain, Surf, Kelp, Bubbles, Vent, Ridge, HabitatCount };
  struct HabitatSound {
    std::array<std::array<float, 2>, HabitatCount> level{}, target{};
    float low[2]{}, mid[2]{}, bubble = 0, bubblePhase = 0, bubbleHz = 0;
    float insectPhase = 0, chirpPhase = 0;
    float canopy = 0, canopyTarget = 0, rain = 0, rainTarget = 0;
    float altitude = 0, altitudeTarget = 0;
    float caveEnclosure = 0, caveEnclosureTarget = 0;
    float caveDrip = 0, caveDripTarget = 0;
    float caveReverb = 0, caveReverbTarget = 0;
    float caveAir[2]{};
    float dripAmp[3]{}, dripPhase[3]{}, dripHz[3]{}, dripPan[3]{};
    static constexpr unsigned reverbMask = 4095u;
    std::array<std::array<float, 4096>, 2> reverbBuf{};
    float reverbLp[2]{};
    unsigned reverbWrite = 0;
    bool reverbActive = false;
    float leafDrip = 0, leafDripPan = 0;
    BandPass canopyLeaf[2]{};
    std::minstd_rand random{4167};
  } habitat;

  void collectHabitat(const planet::FaunaAudioCue::HabitatBeds &b) {
    auto set = [&](HabitatLayer layer, Clip clip, float gain, float pan,
                   float distance = 0.f) {
      bank.bed(clip, gain, pan, distance);
      float dry = bank.has(clip) ? 0.f : gain;
      habitat.target[layer] = {dry * std::sqrt(.5f - .5f * pan),
                               dry * std::sqrt(.5f + .5f * pan)};
    };
    const float canopy =
        std::isfinite(b.canopy) ? std::clamp(b.canopy, 0.f, 1.f) : 0.f;
    set(Jungle, Clip::Jungle, .30f * b.jungle, 0);
    // Dense overhead canopy shelters direct rain wash (spectral low-pass +
    // level reduction) while leafDrip & canopyRustle add warm foliage texture.
    set(Rain, Clip::Rain, .62f * b.rain * (1.f - .08f * canopy), 0,
        175.f * canopy);
    set(Surf, Clip::Surf, .50f * b.surf, b.surfPan, b.surfDistance);
    set(Kelp, Clip::Kelp, .32f * b.kelp, 0);
    set(Bubbles, Clip::Bubbles, .42f * b.bubbles, b.bubblesPan, b.bubblesDistance);
    set(Vent, Clip::Vent, .54f * b.vent, b.ventPan, b.ventDistance);
    set(Ridge, Clip::Ridge, .42f * b.ridge, b.ridgePan, b.ridgeDistance);
    habitat.canopyTarget = std::isfinite(b.canopy) ? std::clamp(b.canopy, 0.f, 1.f) : 0.f;
    habitat.rainTarget = std::isfinite(b.rain) ? std::clamp(b.rain, 0.f, 1.f) : 0.f;
    habitat.altitudeTarget =
        std::isfinite(b.altitudeMetres) ? std::clamp(b.altitudeMetres, 0.f, 2000.f) : 0.f;
    habitat.caveEnclosureTarget =
        std::isfinite(b.caveEnclosure) ? std::clamp(b.caveEnclosure, 0.f, 1.f) : 0.f;
    habitat.caveDripTarget =
        std::isfinite(b.caveDrip) ? std::clamp(b.caveDrip, 0.f, 1.f) : 0.f;
    habitat.caveReverbTarget =
        std::isfinite(b.caveReverb) ? std::clamp(b.caveReverb, 0.f, 1.f) : 0.f;
  }

  struct ExtremeWeatherSound {
    std::uint32_t seenThunderSeq = 0;
    float thunderAge = 0.f, thunderDuration = 0.f, thunderGain = 0.f;
    float thunderPan = 0.f, thunderBright = 0.f;
    float thunderLow[2]{}, thunderSub[2]{};
    float alpineLevel = 0.f, alpineTarget = 0.f;
    float sandLevel = 0.f, sandTarget = 0.f;
    BandPass howl[2]{}, grit[2]{};
  } extreme;

  void collectExtremeWeather(const planet::FaunaAudioCue::ExtremeWeather &e,
                             const planet::FaunaAudioCue::HabitatBeds &b) {
    extreme.alpineTarget =
        std::isfinite(e.alpineWindMod) ? std::clamp(e.alpineWindMod, 0.f, 1.f) : 0.f;
    extreme.sandTarget =
        std::isfinite(e.sandScourMod) ? std::clamp(e.sandScourMod, 0.f, 1.f) : 0.f;
    if (extreme.alpineTarget > 0.f || extreme.sandTarget > 0.f) {
      float ridgeGain = std::max(.42f * b.ridge,
                                 std::max(.58f * extreme.alpineTarget,
                                          .44f * extreme.sandTarget));
      bank.bed(Clip::Ridge, ridgeGain, b.ridgePan, 0.f);
    }
    if (e.thunderSeq != extreme.seenThunderSeq) {
      extreme.seenThunderSeq = e.thunderSeq;
      if (std::isfinite(e.thunderGain) && e.thunderGain > 0.f) {
        const float dist = std::isfinite(e.thunderDistanceM)
                               ? std::max(0.f, e.thunderDistanceM)
                               : 0.f;
        const float pan =
            std::isfinite(e.thunderPan) ? std::clamp(e.thunderPan, -1.f, 1.f) : 0.f;
        const float gain = std::clamp(e.thunderGain, 0.f, 1.f);
        // Trigger Living World Audio S2 sampled thunder rumble + close crack.
        bank.play(Clip::Rumble, std::clamp(dist * .004f, 0.f, 8.f), pan, gain, .70f);
        if (dist < 1300.f)
          bank.play(Clip::Fracture, std::clamp(dist * .012f, 0.f, 10.f), pan,
                    gain * .72f, .65f);
        // Arm distance-stretched low-frequency rolling thunder tail.
        extreme.thunderAge = 0.f;
        extreme.thunderDuration = std::clamp(3.2f + dist * .0018f, 3.2f, 6.8f);
        extreme.thunderGain = gain;
        extreme.thunderPan = pan;
        extreme.thunderBright = std::exp(-dist / 1100.f);
      }
    }
  }

  void mixExtremeWeather(float (&out)[2], const float (&white)[2], float t) {
    auto &x = extreme;
    if (x.thunderDuration <= 0.f && x.alpineLevel <= 1e-5f &&
        x.alpineTarget <= 0.f && x.sandLevel <= 1e-5f && x.sandTarget <= 0.f)
      return;
    x.alpineLevel += .0006f * (x.alpineTarget - x.alpineLevel);
    if (x.alpineTarget == 0.f && x.alpineLevel < 1e-5f)
      x.alpineLevel = 0.f;
    x.sandLevel += .0006f * (x.sandTarget - x.sandLevel);
    if (x.sandTarget == 0.f && x.sandLevel < 1e-5f)
      x.sandLevel = 0.f;

    float thunderSample[2]{};
    if (x.thunderDuration > 0.f) {
      const float age = x.thunderAge;
      x.thunderAge += 1.f / sampleRate;
      if (x.thunderAge >= x.thunderDuration) {
        x.thunderDuration = 0.f;
      } else {
        const float attack = std::min(1.f, age / .022f);
        const float crack =
            x.thunderBright * std::exp(-age * 14.f) * (.55f + .45f * std::sin(age * 95.f));
        const float rollMod =
            .58f + .26f * std::sin(age * 4.3f + 1.4f * std::sin(age * 1.9f)) +
            .16f * std::cos(age * 8.1f - .7f);
        const float decay = std::exp(-age / (.40f * x.thunderDuration));
        const float fadeOut = std::clamp((x.thunderDuration - age) / .55f, 0.f, 1.f);
        const float panL = std::sqrt(.5f - .44f * x.thunderPan);
        const float panR = std::sqrt(.5f + .44f * x.thunderPan);
        for (int ear = 0; ear < 2; ++ear) {
          x.thunderLow[ear] += .019f * (white[ear] - x.thunderLow[ear]);
          x.thunderSub[ear] += .0055f * (x.thunderLow[ear] - x.thunderSub[ear]);
          float boom = attack * decay * fadeOut *
                       (2.35f * rollMod * x.thunderSub[ear] +
                        .85f * rollMod * x.thunderLow[ear] +
                        .32f * crack * white[ear]);
          thunderSample[ear] = boom * x.thunderGain * (ear == 0 ? panL : panR);
        }
      }
    }

    float alpineSample[2]{};
    if (x.alpineLevel > 1e-5f) {
      float gust = .55f + .45f * std::sin(t * 1.35f + .8f * std::sin(t * .47f));
      float howlHz = 270.f + 220.f * gust;
      for (int ear = 0; ear < 2; ++ear) {
        float hz = howlHz + (ear ? 32.f : -28.f);
        float whistle = x.howl[ear].filter(white[ear], radiansPerHz * hz, .24f);
        alpineSample[ear] = x.alpineLevel * (.16f * gust * whistle + .08f * habitat.low[ear]);
      }
    }

    float sandSample[2]{};
    if (x.sandLevel > 1e-5f) {
      float scour = .50f + .50f * std::sin(t * 2.15f + 1.1f * std::cos(t * .73f));
      float gritHz = 2650.f + 1650.f * scour;
      for (int ear = 0; ear < 2; ++ear) {
        float hz = gritHz + (ear ? 240.f : -210.f);
        float hiss = x.grit[ear].filter(white[ear], radiansPerHz * hz, .62f);
        sandSample[ear] = x.sandLevel * (.13f * (.45f + .55f * scour) * hiss +
                                         .07f * habitat.mid[ear]);
      }
    }

    for (int ear = 0; ear < 2; ++ear)
      out[ear] += thunderSample[ear] + alpineSample[ear] + sandSample[ear];
  }

  void mixHabitat(float (&out)[2], const float (&white)[2], float windLevel) {
    auto &h = habitat;
    h.canopy += .00045f * (h.canopyTarget - h.canopy);
    h.rain += .00045f * (h.rainTarget - h.rain);
    h.altitude += .00045f * (h.altitudeTarget - h.altitude);
    h.caveEnclosure += .00085f * (h.caveEnclosureTarget - h.caveEnclosure);
    h.caveDrip += .00085f * (h.caveDripTarget - h.caveDrip);
    h.caveReverb += .00085f * (h.caveReverbTarget - h.caveReverb);
    // Subterranean water drips: pitch-rising resonant droplets inside caves.
    if (h.caveDrip > .01f &&
        float(h.random()) / float(h.random.max()) < (4.8f * h.caveDrip) / sampleRate) {
      for (int v = 0; v < 3; ++v) {
        if (h.dripAmp[v] <= .002f) {
          float r1 = float(h.random()) / float(h.random.max());
          float r2 = float(h.random()) / float(h.random.max());
          h.dripAmp[v] = (.045f + .065f * r1) * h.caveDrip;
          h.dripPhase[v] = 0.f;
          h.dripHz[v] = 680.f + 1120.f * r1 * r1;
          h.dripPan[v] = 2.f * r2 - 1.f;
          break;
        }
      }
    }
    float dripStereo[2]{};
    for (int v = 0; v < 3; ++v) {
      if (h.dripAmp[v] > .0002f) {
        float sig = h.dripAmp[v] * oscillate(h.dripPhase[v], h.dripHz[v]);
        h.dripAmp[v] *= .9978f;
        h.dripHz[v] = std::min(2800.f, h.dripHz[v] * 1.00038f);
        float rightShare = .5f + .45f * h.dripPan[v];
        dripStereo[0] += sig * std::sqrt(1.f - rightShare);
        dripStereo[1] += sig * std::sqrt(rightShare);
      }
    }
    float gas = std::max(h.level[Bubbles][0], h.level[Bubbles][1]);
    if (gas > .0001f && float(h.random()) / h.random.max() < 9.f / sampleRate) {
      h.bubble = .46f;
      h.bubblePhase = 0;
      h.bubbleHz = 360.f + 840.f * float(h.random()) / h.random.max();
    }
    float bubble = 0.f;
    if (h.bubble > .0001f) {
      bubble = h.bubble * oscillate(h.bubblePhase, h.bubbleHz);
      h.bubble *= .9987f;
      h.bubbleHz *= 1.00018f;
    }
    float insect = 0.f;
    if (h.level[Jungle][0] > .0001f) {
      float envelope = std::max(0.f, oscillate(h.chirpPhase, 3.7f + 1.3f * common));
      insect = .12f * envelope * envelope * oscillate(h.insectPhase, 3050.f + 180.f * envelope);
    }
    float canopyDrive = h.canopy * std::clamp(.16f + .90f * windLevel + .35f * h.rain, 0.f, 1.4f);
    if (h.canopy > .05f && h.rain > .05f &&
        float(h.random()) / h.random.max() < (24.f * h.canopy * h.rain) / sampleRate) {
      h.leafDrip = .065f + .065f * float(h.random()) / h.random.max();
      h.leafDripPan = 2.f * float(h.random()) / h.random.max() - 1.f;
    }
    h.leafDrip *= .994f;
    for (int ear = 0; ear < 2; ++ear) {
      for (int layer = 0; layer < HabitatCount; ++layer)
        h.level[layer][ear] += .00045f * (h.target[layer][ear] - h.level[layer][ear]);
      h.low[ear] += .012f * (white[ear] - h.low[ear]);
      h.mid[ear] += .15f * (white[ear] - h.mid[ear]);
      float low = h.low[ear], mid = h.mid[ear];
      float high = white[ear] - mid;
      float canopyRustle = 0.f;
      if (canopyDrive > .0005f) {
        float leafHz = 1480.f + 780.f * std::min(1.f, windLevel) + (ear ? 110.f : -90.f);
        float leaf = h.canopyLeaf[ear].filter(white[ear], radiansPerHz * leafHz, .72f);
        float dripGain = h.leafDrip * (ear ? (.5f + .4f * h.leafDripPan) : (.5f - .4f * h.leafDripPan));
        canopyRustle = canopyDrive * (.055f * leaf + .005f * high) + dripGain * mid;
      }
      // Subtle dark cavern Helmholtz low-pass room tone + resonant water drips.
      float caveAmb = 0.f;
      if (h.caveEnclosure > .001f || dripStereo[ear] != 0.f) {
        h.caveAir[ear] += .0045f * (white[ear] - h.caveAir[ear]);
        caveAmb = h.caveEnclosure * (.048f * h.caveAir[ear] + .010f * low) +
                  dripStereo[ear];
      }
      out[ear] += h.level[Jungle][ear] * (insect + .10f * mid) +
                  h.level[Rain][ear] * (.30f * high + .24f * mid) +
                  h.level[Surf][ear] * (.50f * low + .30f * mid) +
                  h.level[Kelp][ear] * (.73f * low + .06f * mid) +
                  h.level[Bubbles][ear] * bubble +
                  h.level[Vent][ear] * (1.2f * low + .12f * mid) +
                  h.level[Ridge][ear] * (.70f * low + .32f * mid) +
                  canopyRustle + caveAmb;
    }
  }

  void synthesize(float *samples, int frames, float time, float wind,
                  const root_vault::CreekSound *water,
                  const cliff_flight::RunnerState *runner,
                  const planet::FaunaAudioCue *fauna) {
    const float safeTime = std::isfinite(time) ? time : 0.f;
    const float gain =
        std::isfinite(wind) ? std::clamp(wind, 0.f, 3.f) : 0.f;
    const float targetSub = (water && std::isfinite(water->submerged))
                                ? std::clamp(water->submerged, 0.f, 1.f)
                                : 0.f;
    const float safeSeaDepth = (water && std::isfinite(water->seaDepth))
                                   ? std::clamp(water->seaDepth, 0.f, 500.f)
                                   : 0.f;
    if (runner) {
      collectPaws(*runner);
      collectWings(*runner);
      collectFoley(*runner);
    }
    const planet::FaunaAudioCue quiet{};
    const auto &snapshot = fauna ? *fauna : quiet;
    collectWildlife(snapshot, frames);
    collectHabitat(snapshot.beds);
    collectExtremeWeather(snapshot.extreme, snapshot.beds);
    bank.setSubmersion(targetSub, safeSeaDepth);
    std::fill_n(samples, 2 * frames, 0.f);
    bank.mix(samples, frames);
    for (int i = 0; i < frames; ++i) {
      float t = safeTime + float(i) / sampleRate;
      float gust = .5f + .5f * std::sin(t * 1.55f - 1.15f);
      common += .024f * (noise() - common);
      const float white[] = {noise(), noise()};
      left += .105f * (white[0] - left);
      right += .105f * (white[1] - right);
      float shelter = (1.f - .28f * habitat.canopy) *
                      (1.f - .85f * habitat.caveEnclosure);
      float altBoost = 1.f + .18f * std::min(1.f, habitat.altitude / 120.f);
      level += .002f * (gain * shelter * altBoost * (.26f + .54f * gust) - level);
      float width = .12f + .24f * gust;
      float ambient[2] = {(common + width * left) * level,
                          (common + width * right) * level};
      if (runner) {
        mixWings(ambient, white, *runner);
        mixPaws(ambient);
        mixFoley(ambient, white, *runner);
      }
      submerged += .002f * (targetSub - submerged);
      float handoffGain = 1.f;
      if (handoffRemaining > 0 && handoffTotal > 0) {
        const float phase =
            1.f - float(handoffRemaining--) / float(handoffTotal);
        handoffGain = 0.88f + 0.12f * std::cos(tau * phase);
      }
      float wildlifeMix[2]{};
      if (fauna) {
        mixWildlife(wildlifeMix, *fauna, white[0]);
        mixHabitat(wildlifeMix, white, level);
        mixExtremeWeather(wildlifeMix, white, t);
      }
      float dryStereo[2]{};
      for (int ear = 0; ear < 2; ++ear) {
        float value = ambient[ear];
        if (water) {
          auto &c = channels[ear];
          const float targetRush = std::isfinite(water->rush[ear])
                                       ? std::clamp(water->rush[ear], 0.f, 4.f)
                                       : 0.f;
          const float targetRiffles =
              std::isfinite(water->riffles[ear])
                  ? std::clamp(water->riffles[ear], 0.f, 4.f)
                  : 0.f;
          c.rush += .0015f * (targetRush - c.rush);
          c.riffles += .0015f * (targetRiffles - c.riffles);
          float randomValue = float(waterRandom()) / float(waterRandom.max());
          float n = 2.f * randomValue - 1.f;
          c.body += .027f * (n - c.body);
          c.fast += .43f * (n - c.fast);
          c.slow += .091f * (n - c.slow);
          // Short, independently pitched bubble resonances rise above the wash.
          // Their density and level come from breaking flow at the listener.
          constexpr float decay = .9971f;
          if (randomValue < (.6f + 43.f * c.riffles) / sampleRate) {
            float size = float(waterRandom()) / float(waterRandom.max());
            float hz =
                (410.f + 1170.f * size * size) * (1.f - .56f * submerged);
            float angle = 6.2831853f * hz / sampleRate;
            c.coefficient = 2.f * decay * std::cos(angle);
            c.previous = -std::sin(angle) * (.02f + .11f * c.riffles) *
                         (1.f - .46f * size) / decay;
            c.bubble = 0.f;
          }
          float ring = c.coefficient * c.bubble - decay * decay * c.previous;
          c.previous = c.bubble;
          c.bubble = ring;
          float wash = c.rush * (.39f * c.body + .10f * (c.slow - c.body));
          float hiss = c.riffles * .48f * (c.fast - c.slow);
          float surface = value + wash + hiss + c.riffles * ring;
          float drowned = .035f * value + 1.8f * wash + .52f * hiss +
                          1.45f * c.riffles * ring;
          if (safeSeaDepth > 0.f) {
            float deep = safeSeaDepth / (35.f + safeSeaDepth);
            float creak = std::sin(t * 516.f + 3.f * std::sin(t * 14.f));
            const float current = std::isfinite(water->marineCurrent)
                                      ? std::clamp(water->marineCurrent, 0.f, 4.f)
                                      : 0.f;
            const float stress = std::isfinite(water->hullStress)
                                     ? std::clamp(water->hullStress, 0.f, 2.f)
                                     : 0.f;
            drowned += .12f * (.28f + deep + current) * c.body +
                       .035f * stress * creak;
            if (!fauna && std::isfinite(water->vent))
              drowned += std::clamp(water->vent, 0.f, 2.f) *
                         (.18f * c.slow + .09f * c.fast);
          }
          float cutoff =
              .047f / (1.f + .013f * std::min(200.f, safeSeaDepth));
          c.subLow += cutoff * (drowned - c.subLow);
          value = surface + submerged * (c.subLow - surface);
        }
        dryStereo[ear] = value + wildlifeMix[ear] + samples[2 * i + ear];
      }
      // Subterranean rock-cavern multi-tap echo / acoustic reverberation.
      // Completely bypassed outdoors for bit-identical non-cave audio.
      if (habitat.caveReverb > .0005f || habitat.reverbActive) {
        const float wet = .38f * habitat.caveReverb;
        const float fb = .32f + .26f * habitat.caveReverb;
        const unsigned wIdx = habitat.reverbWrite;
        float echo[2]{};
        for (int ear = 0; ear < 2; ++ear) {
          const int other = 1 - ear;
          const auto &buf = habitat.reverbBuf[ear];
          const auto &xbuf = habitat.reverbBuf[other];
          float t1 = buf[(wIdx - 919u) & HabitatSound::reverbMask];
          float t2 = xbuf[(wIdx - 1777u) & HabitatSound::reverbMask];
          float t3 = buf[(wIdx - 2837u) & HabitatSound::reverbMask];
          float t4 = xbuf[(wIdx - 3989u) & HabitatSound::reverbMask];
          echo[ear] = .34f * t1 + .28f * t2 + .22f * t3 + .16f * t4;
        }
        float energy = 0.f;
        for (int ear = 0; ear < 2; ++ear) {
          habitat.reverbLp[ear] += .22f * ((dryStereo[ear] + fb * echo[ear]) - habitat.reverbLp[ear]);
          if (std::abs(habitat.reverbLp[ear]) < 1e-20f)
            habitat.reverbLp[ear] = 0.f;
          habitat.reverbBuf[ear][wIdx] = habitat.reverbLp[ear];
          dryStereo[ear] += wet * echo[ear];
          energy += std::abs(habitat.reverbLp[ear]) + std::abs(echo[ear]);
        }
        habitat.reverbWrite = (wIdx + 1u) & HabitatSound::reverbMask;
        habitat.reverbActive = (habitat.caveReverb > .0005f) || (energy > 1e-5f);
      }
      for (int ear = 0; ear < 2; ++ear) {
        float value = dryStereo[ear] * handoffGain;
        // Unity gain up to the knee, then a smooth ceiling <= -1.0 dBTP.
        if (!std::isfinite(value))
          value = 0.f;
        if ((fauna || runner) && std::abs(value) > .48f)
          value = std::copysign(
              .48f + .227f * std::tanh((std::abs(value) - .48f) / .227f),
              value);
        else
          value = living_audio::Mixer::softCeiling(value, .72f, .885f);
        samples[2 * i + ear] = std::clamp(value, -1.f, 1.f);
      }
    }
  }

  float noise() { return 2.f * (float(random()) / float(random.max())) - 1.f; }

public:
  WindAudio() = default;
  explicit WindAudio(const std::filesystem::path &bankDirectory)
      : bank(bankDirectory) {}
  WindAudio(const WindAudio &) = delete;
  WindAudio &operator=(const WindAudio &) = delete;

  const living_audio::Mixer &mixer() const noexcept { return bank; }

  bool open() {
    initialized = SDL_InitSubSystem(SDL_INIT_AUDIO);
    if (initialized) {
      SDL_AudioSpec spec{SDL_AUDIO_F32, 2, sampleRate};
      stream = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK,
                                         &spec, nullptr, nullptr);
    }
    if (!stream)
      std::clog << "Wind audio unavailable: " << SDL_GetError() << '\n';
    return stream != nullptr;
  }

  ~WindAudio() {
    if (stream)
      SDL_DestroyAudioStream(stream);
    if (initialized)
      SDL_QuitSubSystem(SDL_INIT_AUDIO);
  }

  void restart() {
    bank.reset();
    wildlife = {};
    habitat = {};
    extreme = {};
    wildlifeRandom.seed(731);
    wildlifeGlobalGap = 0;
    seenPawSeq = 0;
    paws = {};
    pawRandom.seed(19477);
    wing = {};
    foley = {};
    if (stream)
      SDL_ClearAudioStream(stream);
    random.seed(7811);
    common = left = right = level = submerged = 0;
    handoffRemaining = handoffTotal = 0;
    channels = {};
    waterRandom.seed(83621);
  }

  // Smooth anti-click gain envelope for live gameplay mode switches without
  // clearing the audio stream or resetting active Living World Audio beds.
  void beginModeHandoff(float rampSeconds = 0.08f) noexcept {
    const float clamped =
        std::isfinite(rampSeconds) ? std::clamp(rampSeconds, 0.02f, 0.30f) : 0.08f;
    handoffTotal = std::max(1, int(std::lround(clamped * sampleRate)));
    handoffRemaining = handoffTotal;
  }

  void disarmRunner() noexcept {
    paws = {};
    wing = {};
    foley = {};
  }

  float submersionSmoothed() const noexcept { return submerged; }

  // Sync event and edge trackers to an already-staged or teleported runner so
  // frame 0 never emits phantom paw, fold, stroke, vocal, or impact bursts.
  void prime(const cliff_flight::RunnerState &runner) {
    seenPawSeq = runner.pawEventCount;
    wing.prevSpread = runner.spread;
    wing.prevStroke = std::clamp(runner.stroke, 0.f, 1.f);
    wing.prevContact = runner.contact;
    wing.contactInit = true;
    wing.takeoffTriggered = false;
    wing.sweeping = runner.contact == cliff_flight::Contact::Air &&
                    std::max(runner.wingSweep, .85f * std::abs(runner.bank)) > .30f;
    foley.seenVocalSeq = runner.vocalSeq;
    foley.prevImpact = runner.impact;
  }

  // Fill caller-owned float32 stereo, using the same bounded blocks as SDL.
  void render(float *samples, int frames, float time, float wind,
              const root_vault::CreekSound *water = nullptr,
              const cliff_flight::RunnerState *runner = nullptr,
              const planet::FaunaAudioCue *fauna = nullptr) {
    for (int done = 0; done < frames;) {
      int count = std::min(queueFrames, frames - done);
      synthesize(samples + 2 * done, count, time + float(done) / sampleRate,
                 wind, water, runner, fauna);
      done += count;
    }
  }

  // Capture writes native-endian interleaved float32 stereo at 48 kHz. Integer
  // sample boundaries keep fractional samples per video frame from drifting.
  void writeFrame(std::ostream &output, int frame, int fps, float time,
                  float wind, const root_vault::CreekSound *water,
                  const cliff_flight::RunnerState *runner = nullptr,
                  const planet::FaunaAudioCue *fauna = nullptr) {
    auto boundary = [fps](std::int64_t i) { return i * sampleRate / fps; };
    int count = int(boundary(std::int64_t(frame) + 1) - boundary(frame));
    std::array<float, queueFrames * 2> samples;
    for (int done = 0; done < count;) {
      int batch = std::min(queueFrames, count - done);
      synthesize(samples.data(), batch, time + float(done) / sampleRate, wind,
                 water, runner, fauna);
      output.write(reinterpret_cast<const char *>(samples.data()),
                   batch * frameBytes);
      done += batch;
    }
  }

  void update(float time, float wind, bool shouldPause,
              const root_vault::CreekSound *water = nullptr,
              const cliff_flight::RunnerState *runner = nullptr,
              const planet::FaunaAudioCue *fauna = nullptr) {
    if (!stream)
      return;
    if (shouldPause) {
      if (!paused) {
        SDL_PauseAudioStreamDevice(stream);
        SDL_ClearAudioStream(stream);
        level = 0;
        paused = true;
      }
      return;
    }
    int bytes = SDL_GetAudioStreamQueued(stream);
    if (bytes < 0)
      return;
    int queued = bytes / frameBytes;
    int frames = std::max(0, queueFrames - queued);
    if (frames) {
      std::array<float, queueFrames * 2> samples;
      synthesize(samples.data(), frames, time + float(queued) / sampleRate,
                 wind, water, runner, fauna);
      SDL_PutAudioStreamData(stream, samples.data(), frames * frameBytes);
    }
    if (paused)
      paused = !SDL_ResumeAudioStreamDevice(stream);
  }
};
