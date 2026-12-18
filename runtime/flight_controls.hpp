#pragma once
#include "flight_state.hpp"
#include <SDL3/SDL.h>
namespace cliff_flight {
struct Controls {
  SDL_Gamepad *pad = nullptr;
  bool initialized = false;
  void open() {
    if (!initialized)
      initialized = SDL_InitSubSystem(SDL_INIT_GAMEPAD);
    if (!initialized || pad)
      return;
    int count = 0;
    auto ids = SDL_GetGamepads(&count);
    if (count > 0)
      pad = SDL_OpenGamepad(ids[0]);
    SDL_free(ids);
  }
  void disconnected(SDL_JoystickID id) {
    if (pad && id == SDL_GetGamepadID(pad)) {
      SDL_CloseGamepad(pad);
      pad = nullptr;
      open();
    }
  }
  ~Controls() {
    if (pad)
      SDL_CloseGamepad(pad);
    if (initialized)
      SDL_QuitSubSystem(SDL_INIT_GAMEPAD);
  }
  Input read() const {
    const bool *k = SDL_GetKeyboardState(nullptr);
    Input in;
    in.bank = float(k[SDL_SCANCODE_D] || k[SDL_SCANCODE_RIGHT]) -
              float(k[SDL_SCANCODE_A] || k[SDL_SCANCODE_LEFT]);
    in.pitch = float(k[SDL_SCANCODE_W] || k[SDL_SCANCODE_UP]) -
               float(k[SDL_SCANCODE_S] || k[SDL_SCANCODE_DOWN]);
    in.beat = k[SDL_SCANCODE_SPACE];
    in.flare = k[SDL_SCANCODE_LSHIFT] || k[SDL_SCANCODE_RSHIFT];
    in.walkMod = k[SDL_SCANCODE_LCTRL] || k[SDL_SCANCODE_RCTRL] ||
                 k[SDL_SCANCODE_LALT] || k[SDL_SCANCODE_RALT];
    in.hop = k[SDL_SCANCODE_E];
    if (pad) {
      auto axis = [&](SDL_GamepadAxis axis) {
        float v = SDL_GetGamepadAxis(pad, axis) / 32767.f;
        return std::copysign(std::clamp((std::abs(v) - .13f) / .87f, 0.f, 1.f),
                             v);
      };
      in.bank = clampUnit(in.bank + axis(SDL_GAMEPAD_AXIS_LEFTX));
      in.pitch = clampUnit(in.pitch - axis(SDL_GAMEPAD_AXIS_LEFTY));
      in.beat |= SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_SOUTH);
      in.flare |= axis(SDL_GAMEPAD_AXIS_LEFT_TRIGGER) > .15f ||
                  SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_LEFT_SHOULDER);
      in.hop |= SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_EAST);
    }
    return in;
  }
  void readLook(float &yawRate, float &pitchRate) const {
    yawRate = pitchRate = 0.f;
    if (!pad)
      return;
    auto axis = [&](SDL_GamepadAxis axis) {
      float v = SDL_GetGamepadAxis(pad, axis) / 32767.f;
      return std::copysign(std::clamp((std::abs(v) - .15f) / .85f, 0.f, 1.f),
                           v);
    };
    yawRate = axis(SDL_GAMEPAD_AXIS_RIGHTX) * 2.2f;
    pitchRate = axis(SDL_GAMEPAD_AXIS_RIGHTY) * 1.4f;
  }
};
} // namespace cliff_flight
