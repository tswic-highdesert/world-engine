#include "creek_flow.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using creek_flow::Cell;
using creek_flow::Config;
using creek_flow::Solver;

void require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}

void lakeAtRest() {
  Config c;
  c.nx = 27;
  c.nz = 47;
  c.dx = .18f;
  c.dz = .27f;
  c.upstreamStage = c.downstreamStage = -1.25f;
  c.tickSeconds = .067f;
  std::vector<float> bed(c.nx * c.nz);
  for (int z = 0; z < c.nz; ++z)
    for (int x = 0; x < c.nx; ++x)
      bed[z * c.nx + x] = -1.64f + .48f * std::sin(x * .39f + z * .23f) +
                          .16f * std::cos(z * .47f);
  Solver lake(c, bed, c.upstreamStage);
  auto initial = lake.cells();
  lake.advanceTicks(140);
  for (std::size_t i = 0; i < bed.size(); ++i) {
    const Cell &s = lake.cells()[i];
    require(std::abs(s.depth - initial[i].depth) < 2.e-6f &&
                std::hypot(s.qx, s.qz) < 2.e-6f,
            "Resting lake or dry shoreline moved");
  }
}

void obstacleAndBudget() {
  Config c;
  c.nx = 27;
  c.nz = 65;
  c.dx = c.dz = .30f;
  c.tickSeconds = .04f;
  c.upstreamStage = .21f;
  c.initialDownstreamStage = -.04f;
  c.warmStart = true;
  c.inflowPerWidth = .68f;
  c.manning = .04f;
  std::vector<float> bed(c.nx * c.nz);
  for (int z = 0; z < c.nz; ++z)
    for (int x = 0; x < c.nx; ++x) {
      float lateral = (x - 13) * c.dx, along = (z - 28) * c.dz;
      float rock =
          1.55f * std::exp(-(lateral * lateral + along * along) / .66f);
      bed[z * c.nx + x] = -.84f - .002f * z + .034f * lateral * lateral + rock;
    }
  Solver creek(c, bed, c.upstreamStage), replay(c, bed, c.upstreamStage);
  double initialVolume = creek.volume();
  require(creek.at(13, 54).qz > 0.f,
          "Warm start left the downstream reach stagnant");
  creek.advanceTicks(900);
  for (int i = 0; i < 9; ++i)
    replay.advanceTicks(100);
  float lateralFlow = 0.f, outletFlow = 0.f;
  for (int z = 17; z <= 40; ++z)
    for (int x = 3; x < 24; ++x)
      lateralFlow = std::max(lateralFlow, std::abs(creek.at(x, z).qx));
  for (int x = 0; x < c.nx; ++x)
    outletFlow += creek.at(x, c.nz - 2).qz * c.dx;
  require(creek.at(13, 28).depth == 0.f && lateralFlow > .03f,
          "Current failed to divert around exposed rock");
  require(outletFlow > 1.f && creek.outletVolume() > 0.,
          "Positive downstream discharge expected");
  for (std::size_t i = 0; i < bed.size(); ++i) {
    Cell s = creek.cells()[i], other = replay.cells()[i];
    require(s.depth >= 0 && std::isfinite(s.depth + s.qx + s.qz),
            "Invalid fluid state");
    require(s.depth == other.depth && s.qx == other.qx && s.qz == other.qz,
            "Fixed-tick replay diverged");
  }
  double finalVolume = creek.volume();
  require(std::abs(finalVolume - initialVolume - creek.inletVolume() +
                   creek.outletVolume()) < .003,
          "Inlet and outlet mass budget failed");
  require(finalVolume < 1.30 * initialVolume &&
              finalVolume > .70 * initialVolume,
          "Flowing reach gained or lost excessive water");
}

// A small inlet stage step travels at the linear shallow-water speed sqrt(g h).
void gravityWaveSpeed() {
  for (float depth : {.4f, 1.6f}) {
    Config c;
    c.nx = 1;
    c.nz = 220;
    c.dx = 2.f;
    c.dz = .1f;
    c.tickSeconds = .025f;
    c.manning = 0.f;
    c.upstreamStage = depth + .002f;
    Solver channel(c, std::vector<float>(c.nz, 0.f), depth);
    channel.advanceTicks(120);
    int front = 0;
    for (int z = 0; z < c.nz; ++z)
      if (channel.at(0, z).depth > depth + .0005f)
        front = z;
    float speed = (front + .5f) * c.dz / (120 * c.tickSeconds);
    float expected = std::sqrt(c.gravity * depth);
    require(std::abs(speed - expected) < .10f * expected,
            "Gravity-wave speed disagrees with channel depth");
  }
}

void wettingFront() {
  Config c;
  c.nx = 12;
  c.nz = 60;
  c.dx = c.dz = .25f;
  c.tickSeconds = .04f;
  c.upstreamStage = .48f;
  c.inflowPerWidth = .48f;
  Solver dry(c, std::vector<float>(c.nx * c.nz, 0.f), -1.f);
  require(dry.volume() == 0., "Fixture should start dry");
  dry.advanceTicks(360);
  require(dry.at(6, c.nz - 1).depth > .035f,
          "Water never reached the dry outlet");
  require(std::abs(dry.volume() - dry.inletVolume() + dry.outletVolume()) <
              .001,
          "Wetting front lost water");
}
void receivingPool() {
  Config c;
  c.nx = 5;
  c.nz = 72;
  c.dx = c.dz = .22f;
  c.tickSeconds = .025f;
  c.upstreamStage = 1.1f;
  c.downstreamStage = 1.04f;
  c.inflowPerWidth = .35f;
  c.manning = .046f;
  c.warmStart = true;
  std::vector<float> bed(c.nx * c.nz);
  for (int z = 0; z < c.nz; ++z)
    for (int x = 0; x < c.nx; ++x)
      bed[z * c.nx + x] = .2f - .002f * z;
  Solver creek(c, bed, .67f);
  double original = creek.volume();
  creek.advanceTicks(4);
  require(creek.outletVolume() < 0.,
          "An initially low creek should receive tailwater");
  creek.advanceTicks(1800);
  double settled = creek.volume();
  creek.advanceTicks(600);
  float outletStage = bed.back() + creek.at(2, c.nz - 1).depth;
  require(std::abs(outletStage - c.downstreamStage) < .003f &&
              std::abs(creek.volume() - settled) < .015,
          "Tailwater pool failed to reach a steady stage");
  require(std::abs(creek.volume() - original - creek.inletVolume() +
                   creek.outletVolume()) < .001,
          "Tailwater exchange broke the mass budget");
}

void supercriticalOutlet() {
  Config c;
  c.nx = 3;
  c.nz = 45;
  c.dx = .32f;
  c.dz = .2f;
  c.tickSeconds = .02f;
  c.upstreamStage = .43f;
  c.initialDownstreamStage = .43f - .06f * (c.nz - 1);
  c.warmStart = true;
  c.inflowPerWidth = 4.f;
  c.manning = 0.f;
  std::vector<float> bed(c.nx * c.nz);
  for (int z = 0; z < c.nz; ++z)
    for (int x = 0; x < c.nx; ++x)
      bed[z * c.nx + x] = -.06f * z;
  Solver free(c, bed, c.upstreamStage);
  c.downstreamStage = .28f - .06f * (c.nz - 1);
  Solver pool(c, bed, c.upstreamStage);
  free.advanceTicks(400);
  pool.advanceTicks(400);
  auto a = pool.at(1, c.nz - 1), b = free.at(1, c.nz - 1);
  require(a.qz / a.depth > std::sqrt(c.gravity * a.depth) &&
              std::abs(a.depth - b.depth) < 1.e-5f &&
              std::abs(a.qz - b.qz) < 1.e-5f,
          "Downstream stage altered supercritical outflow");
}

void radialImpact() {
  Config c;
  c.nx = c.nz = 121;
  c.dx = c.dz = .15f;
  c.tickSeconds = .025f;
  c.upstreamStage = c.downstreamStage = .60f;
  Solver pool(c, std::vector<float>(c.nx * c.nz, 0.f), .60f);
  double volume = pool.volume();
  float center = 60.5f * c.dx;
  pool.addRadialImpulse(center, center, .83f, .8f);
  require(pool.volume() == volume && pool.at(59, 60).qx < 0 &&
              pool.at(61, 60).qx > 0 && pool.at(60, 59).qz < 0 &&
              pool.at(60, 61).qz > 0 && pool.at(67, 60).qx == 0,
          "Impact must push water radially within its footprint without adding "
          "water");
  auto amplitude = [&](float minRadius) {
    float peak = 0.f;
    for (int z = 0; z < c.nz; ++z)
      for (int x = 0; x < c.nx; ++x)
        if (c.dx * std::hypot(float(x - 60), float(z - 60)) >= minRadius)
          peak = std::max(peak, std::abs(pool.at(x, z).depth - .60f));
    return peak;
  };
  pool.advanceTicks(5);
  float near = amplitude(0.f);
  pool.advanceTicks(11);
  require(amplitude(1.25f) > .004f,
          "Impact wave did not propagate beyond the contact");
  pool.advanceTicks(64);
  require(near > .02f && amplitude(0.f) < .12f * near &&
              std::abs(pool.volume() - volume) < .001,
          "Impact wave failed to dissipate or conserve water");
}

// A short outgoing wave should leave before the slow stage response can reflect
// it.
void shortWaveAtOutlet() {
  Config c;
  c.nx = 1;
  c.nz = 200;
  c.dx = 1.f;
  c.dz = .1f;
  c.tickSeconds = .0125f;
  c.upstreamStage = c.downstreamStage = 1.f;
  c.manning = 0;
  Solver channel(c, std::vector<float>(c.nz, 0.f), 1.f);
  channel.addRadialImpulse(.5f, 14.25f, .9f, .24f);
  float incident = 0, returned = 0;
  for (int i = 0; i < 390; ++i) {
    channel.advanceTicks();
    float crest = std::abs(channel.at(0, 164).depth - 1.f);
    if (i < 115)
      incident = std::max(incident, crest);
    if (i > 195)
      returned = std::max(returned, crest);
  }
  require(incident > .01f && returned < .15f * incident,
          "Tailwater reflected a short outgoing wave");
}
} // namespace

int main() {
  try {
    lakeAtRest();
    obstacleAndBudget();
    gravityWaveSpeed();
    wettingFront();
    receivingPool();
    supercriticalOutlet();
    radialImpact();
    shortWaveAtOutlet();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
