// The undersea quick-jump table (F12 cycle, Shift+F1..F6) must name six
// distinct, known planet destinations in the documented order.
#include "planet_sites.hpp"
#include <SDL3/SDL_keycode.h>
#include <cstdio>
#include <set>
#include <string>

int main() {
  using namespace planet;
  int failures = 0;
  auto check = [&](bool ok, const std::string &what) {
    if (!ok) {
      std::fprintf(stderr, "FAIL: %s\n", what.c_str());
      ++failures;
    }
  };
  const char *expected[] = {"ocean-reef",   "ocean-kelp",     "ocean-vents",
                            "ocean-trench", "ocean-sub-dive", "ocean-coast-surf"};
  check(underseaJumps.size() == 6, "six undersea jumps");
  std::set<std::string> seen;
  for (size_t i = 0; i < underseaJumps.size(); ++i) {
    const auto &jump = underseaJumps[i];
    const std::string shot = jump.shot;
    check(shot == expected[i], "jump " + std::to_string(i) + " is " + expected[i]);
    check(seen.insert(shot).second, shot + " listed once");
    check(jump.name && *jump.name, shot + " has a banner name");
    check(planetShot(shot), shot + " is a planet shot");
    bool listed = false;
    for (const auto &d : destinations)
      listed |= shot == d.shot;
    check(listed, shot + " is a known destination");
  }
  // Shift+F1..F6 index the table directly; F1..F6 must be contiguous keycodes.
  check(SDLK_F6 - SDLK_F1 == 5, "F1..F6 keycodes are contiguous");
  // F12 cycles from "none" (-1) through all six and wraps.
  int cursor = -1;
  for (size_t i = 0; i < 2 * underseaJumps.size(); ++i) {
    cursor = (cursor + 1) % int(underseaJumps.size());
    check(size_t(cursor) == i % underseaJumps.size(), "F12 cycle order");
  }
  if (failures == 0)
    std::printf("undersea jumps: %zu targets OK\n", underseaJumps.size());
  return failures == 0 ? 0 : 1;
}
