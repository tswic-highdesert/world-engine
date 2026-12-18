[![World Engine — C++17, OpenGL 4.6, Linux](docs/images/cover.jpg)](https://tswic-highdesert.github.io/world-engine/)

<p align="center">
  <a href="https://tswic-highdesert.github.io/world-engine/"><b>Gallery</b></a> &nbsp; · &nbsp;
  <a href="#quick-start"><b>Quick start</b></a> &nbsp; · &nbsp;
  <a href="MODELS.md"><b>Model library</b></a> &nbsp; · &nbsp;
  <a href="WORKFLOW.md"><b>How the agents worked</b></a> &nbsp; · &nbsp;
  <a href="VALIDATION.md"><b>Test results</b></a>
</p>

# World Engine

Fly down from orbit, follow a river through the mountains, then cut through its bank and watch water fill the hole. **World Engine is a playable C++ planet simulation** built to explore terrain, weather, water and creature flight. It's an engine prototype with a free-flight viewer. There’s no campaign or progression system.

[![The monsoon lowlands and the twin openings of Tide Gate](docs/images/monsoon.jpg)](docs/images/monsoon.jpg)

| [![Breaking surf](docs/images/coast.jpg)](docs/images/coast.jpg) | [![Cliff Runner above the dunes](docs/images/runner.jpg)](docs/images/runner.jpg) |
| --- | --- |
| Coastal breakers · `ocean-coast-surf` | Cliff Runner · `planet-runner-dunes` |

All screenshots on this page came from the public build. Open any frame at full size or use its camera name with `./world --shot`.

## Quick start

Use a Linux desktop with OpenGL 4.6 drivers, a C++17 compiler, CMake 3.18+, Python 3, SDL3, GLEW, libpng and json-c development files. The current Cliff Runner is included. The first launch compiles the viewer, builds tree data and compiles shaders. Give it a few minutes.

On Arch Linux, install the dependencies with

```sh
sudo pacman -S --needed base-devel git cmake python sdl3 glew libglvnd libpng json-c
```

Then run

```sh
git clone --depth 1 https://github.com/tswic-highdesert/world-engine.git
cd world-engine
./world
```

The script builds `build/world/outcrop` in Release mode. On a machine short on RAM, build with fewer jobs and run the executable directly.

```sh
cmake -S . -B build/world -DCMAKE_BUILD_TYPE=Release
cmake --build build/world --target outcrop --parallel 2
./build/world/outcrop --shot planet
```

### First flight

| Control | What happens |
| --- | --- |
| Scroll · drag | Descend from orbit · look around |
| W A S D · Q / E | Move · descend / climb |
| F1 · F2 · F3 | Orbit · monsoon lowlands · Glass Dune Sea |
| 1 · 3 · 9 | Brackwater Reach · Undercut Falls · Blue Ice Gate |
| C · Space | Switch between free flight and the Cliff Runner · launch or flap |
| V · left drag | Enter sculpt mode in free flight · edit terrain |
| Tab · [ / ] · Z | Change sculpt tool · adjust radius · undo |
| T · Esc | Cycle simulation speed · quit |

Try flying the same route on a different planet or open a specific camera.

```sh
./world --world-seed storm-archipelago
./world --shot planet-runner-dunes
./world --shot planet-mountains
```

## How big is the world?

The default planet has a **600 km radius** and a **3,770 km equator**. The renderer generates terrain tiles locally on your GPU as you move. A 5½-hour day moves the sunlight across the planet. Flight physics runs at 120 Hz.

| What you get | Approximate size |
| --- | ---: |
| Shallow clone download | 250 MB |
| Files after checkout, excluding Git metadata | 303 MB |
| All 13 optional model packs | 3.21 GB download · 3.34 GB unpacked |
| Development project including authoring material | 3.92 GB |

Allow extra space for compilation and shader caches. These are project sizes. The viewer runs offline without a map server, API key, Git LFS or paid subscription.

## Get the models from the video

The base viewer includes the current Cliff Runner with its groomed fur, leaf-shaped tail and folding wings. The [model library](MODELS.md) adds all the other models, including the Survey Bike, modular characters, animals, plants, rocks and editable Blender scenes. To start with the kelp forest, run

```sh
python3 scripts/models.py underwater kelp-canyon
./world --shot ocean-kelp
```

[![Light filtering through a kelp forest](docs/images/kelp.jpg)](MODELS.md)

Use `python3 scripts/models.py all` for everything or `--list` to choose individual packs. The installer checks SHA-256 hashes. Without a pack, some scenes have fewer props and the console may report missing models. Optional generated sounds, external motion capture data and the studio reference library are excluded.

You can import your own assets with Blender on your PATH.

```sh
./cook-asset path/to/model.glb -o out/cooked/model.pbrbin
./world --shot prop-inspect --prop out/cooked/model.pbrbin
```

## Read the engine

| Start with a question | Implementation | Check |
| --- | --- | --- |
| How does a seed become a planet? | [World parameters](runtime/world_seed.hpp) · [GPU tile cache](runtime/planet_tile_cache.hpp) | [Reopen an exported world](tests/world_seed.py) |
| How does sunlight cross the atmosphere? | [Optical depth](runtime/planet_weather_model.hpp) | [Grazing rays and night](tests/planet_weather.cpp) |
| Where does the water go after a blast? | [Voxel edits](runtime/planet_voxels.hpp) · [Shallow water](runtime/planet_water.hpp) | [Breach and groundwater](tests/planet_voxels.cpp) |
| How do wings and feet follow a curved world? | [Flight and contact](runtime/planet_runner.hpp) | [Runner simulation](tests/planet_runner.cpp) |

[![Rift highlands](docs/images/highlands.jpg)](docs/images/highlands.jpg)

## How agents helped

The most useful assignments ended with something a second person could reproduce. For a dam breach, that meant the same camera before, during and after the blast, plus a measurement of the water downstream.

| Before | Breach | After |
| --- | --- | --- |
| ![Intact dam](docs/images/dam-before.jpg) | ![Water enters the gap](docs/images/dam-during.jpg) | ![Water fills the basin](docs/images/dam-after.jpg) |

[Follow that assignment](WORKFLOW.md) through the model roles, isolated builds, tests and visual review. The workflow helped build the technology. Deciding which interactions are fun still takes human playtesting.

## License and contributions

Copyright © 2026 Tal Swicegood. Original project code and content are licensed under [GNU GPL version 3 only](LICENSE) (`GPL-3.0-only`). [Third-party components and assets](THIRD_PARTY.md) retain their own licenses. See the [contribution guide](CONTRIBUTING.md) for bug reports and patches.
