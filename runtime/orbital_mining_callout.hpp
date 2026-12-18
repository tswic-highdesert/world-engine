#pragma once
#include "orbital_mining_vfx.hpp"
#include "orbital_mining_audio.hpp"

namespace planet::mining {
class OnDemandStrike : public StrikeControl {
  Renderer renderer;
  ThermalBuffer thermal;
  std::unique_ptr<Audio> audio;

public:
  using StrikeControl::StrikeControl;
  void sound(bool muted, Axis eye, V3 right) {
    if (!audio) {
      audio = std::make_unique<Audio>();
      audio->open();
    }
    audio->update(sim, muted, eye, right);
  }
  void mixOffline(float *interleaved, int frames, Axis eye, V3 right) {
    if (!audio)
      audio = std::make_unique<Audio>();
    audio->mixAdd(interleaved, frames, sim, eye, right);
  }
  int bindThermal(Axis eye) {
    if (hasScars()) thermal.bind(sim.scars, eye);
    return int(sim.scars.size());
  }
  void drawOpaque(const RenderFrame &frame) { renderer.drawOpaque(frame, sim); }
  void drawHdr(const RenderFrame &frame, GLuint depth) { renderer.drawHdr(frame, depth, sim); }
};
} // namespace planet::mining
