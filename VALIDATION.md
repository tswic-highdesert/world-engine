# Release validation

The reference machine ran Linux with GCC 16, SDL 3.4, NVIDIA OpenGL 4.6 and a GeForce RTX 5090. The hardware is listed for reproducibility. Minimum requirements have yet to be measured.

## Results

| CTest outcome | Base viewer | With all model packs |
| --- | ---: | ---: |
| Passed | 85 | 103 |
| Failed | 0 | 0 |
| Skipped | 1 | 1 |
| Disabled | 20 | 2 |
| **Registered** | **106** | **106** |

The model packs enable 18 additional integration checks. Both configurations omit two tests for the full audio bank. The motion matching test skips when the separately sourced `out/cooked/human-locomotion.mmdb` is absent.

The current Cliff Runner test loaded 47,471 vertices and 2,954 hair locks. All eleven creature shader programs compiled with empty logs. It also tested folded wing clearance, paw contact, wing symmetry and GPU vertex positions.

## Reproduce the checks

For the larger suite, install the [model packs](MODELS.md) before configuring. Run from the repository root. The full build compiles many versions of the renderer for integration tests. For the viewer alone, use [Quick start](README.md#quick-start).

```sh
cmake -S . -B build/world -DCMAKE_BUILD_TYPE=Release
cmake --build build/world --parallel 4
ctest --test-dir build/world --output-on-failure
```

Run `python3 tests/model_install.py` for five offline installer checks outside CTest.

The reference configuration included Blender and FFmpeg. CMake labels disabled tests for absent model packs `optional-art` and those requiring the complete sound bank `optional-audio`. The public suite decodes each included CC0 sound, checks the synthesized ridge wind and runs the wildlife simulations independently of the optional animal recordings. A skipped check has no passing result. Hardware-dependent tests require a working graphics context.

## Capture a frame

```sh
OUTCROP_STRICT_SHADER_LOG=1 ./build/world/outcrop --shot planet-mountains \
  --width 1920 --height 1080 --frames 1 --capture out/highlands
```

The capture should produce `out/highlands/frame_00000.png` and report `capture GL error 0x0`. On the reference build, all sixteen cameras below completed with strict shader logging and zero OpenGL errors. Missing optional model messages are expected in the public build.

| Study | Camera argument |
| --- | --- |
| Planet | `planet` |
| Landscapes | `planet-mountains`, `planet-jungle`, `planet-desert`, `desert-erg-mesa` |
| Water | `ocean-coast-surf` |
| Additional views with packs | `ocean-reef`, `ocean-kelp`, `jungle-fauna-hero`, `desert-fox-close`, `woodland-floor` |
| Flight | `planet-runner-ground`, `planet-runner-dunes` |
| Excavation | `planet-voxel-dam-before`, `planet-voxel-dam-during`, `planet-voxel-dam-after` |

The [gallery](https://tswic-highdesert.github.io/world-engine/) uses JPEG copies of the captured images. The cover adds typography over the orbital view. The dam images are reduced to 1200 pixels wide for the comparison.
