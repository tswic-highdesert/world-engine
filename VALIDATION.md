# Release validation

The reference machine ran Linux with GCC 16, SDL 3.4, NVIDIA OpenGL 4.6 and a GeForce RTX 5090. These are the verification conditions, not minimum hardware requirements.

## Reproduce the checks

Run from the repository root. The full build compiles many versions of the renderer for integration tests. For the viewer alone, use [Quick start](README.md#quick-start).

```sh
cmake -S . -B build/world -DCMAKE_BUILD_TYPE=Release
cmake --build build/world --parallel 4
ctest --test-dir build/world --output-on-failure
```

The reference configuration registered 106 CTest checks with Blender and FFmpeg installed. CMake labels disabled tests for absent model packs `optional-art` and those requiring the complete sound bank `optional-audio`. The public suite decodes each included CC0 sound, checks the synthesized ridge wind and runs the wildlife simulations independently of the optional animal recordings. A skipped check has no passing result. Hardware-dependent tests require a working graphics context.

## Capture a frame

```sh
OUTCROP_STRICT_SHADER_LOG=1 ./build/world/outcrop --shot planet-mountains \
  --width 1920 --height 1080 --frames 1 --capture out/highlands
```

The capture should produce `out/highlands/frame_00000.png` and report `capture GL error 0x0`. On the reference build, all ten cameras below completed with strict shader logging and zero OpenGL errors. Missing optional model messages are expected in the public build.

| Study | Camera argument |
| --- | --- |
| Planet | `planet` |
| Landscapes | `planet-mountains`, `planet-jungle`, `planet-desert`, `desert-erg-mesa` |
| Water | `ocean-coast-surf` |
| Flight | `planet-runner-dunes` |
| Excavation | `planet-voxel-dam-before`, `planet-voxel-dam-during`, `planet-voxel-dam-after` |

The [gallery](https://tswic-highdesert.github.io/world-engine/) uses JPEG copies of the captured images. The cover adds typography over the orbital view. The dam images are reduced to 1200 pixels wide for the comparison.
