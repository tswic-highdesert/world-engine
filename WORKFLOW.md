# How the agents built a planet

A useful assignment for a coding agent is “open a hole in this dam and prove the water gets through.” A harder one is “make the next ten minutes fun.” World Engine is an experiment in how far the first kind of work can go. The second still needs someone to play it and want another turn.

## What ran in parallel

The project used T3 Code to split work across isolated Git worktrees. Claude Fable 5.2 took on much of the C++, performance work and integration. Claude Opus 5.5 worked on visual changes and independent review. Gemini 4 Neon worked across rendering, environments and gameplay. The roles overlapped. Model names describe the development setup. You can build and run this repository without an agent account.

Each worker could build a separate executable and save its own captures. That mattered when two changes touched the same frame. A change to exposure could make a terrain material look better in one view and destroy the detail in snow everywhere else. The reviewer needed the camera, the seed, the original image and the intended result.

A typical batch went through four steps.

1. **Pick a visible result.** Name the camera, the behavior to change and a nearby case that must keep working. Give one worker ownership of the change.
2. **Make it repeatable.** Pin a world seed and simulation time. Add an assertion for any measurable claim. Save the command with the result.
3. **Review the evidence.** Compare the intended target, the starting frame and the candidate side by side. Check distant silhouettes, close surfaces, shadows, tiling and movement. A passing GPU test cannot tell you that a forest looks convincing.
4. **Integrate and repeat.** Combine the reviewed changes, build Release, rerun the tests, and inspect the same cameras again. Shared shaders and GPU state are common places for two individually sound fixes to interfere.

## Try one assignment yourself

Take the dam example. The [terrain editor](runtime/planet_voxels.hpp) stores a local change to the ground. The [water simulation](runtime/planet_water.hpp) keeps a rolling 512 × 512 grid. The two have to agree on the new riverbed without wiping out the water already in motion.

The [voxel test](tests/planet_voxels.cpp) measures the bed before and after a blast, samples the rush through the gap, then checks that the wave reaches a downstream probe. It also excavates an isolated pit and advances the solver 9,000 ticks to check groundwater. A hole that looks right but leaves the river suspended in midair fails the test.

From a Linux desktop with OpenGL 4.6, after running `./world` once and closing the viewer, run

```sh
cmake --build build/world --target planet_voxels_test --parallel 4
ctest --test-dir build/world -R '^planet_voxels$' --output-on-failure
for stage in before during after; do
  OUTCROP_STRICT_SHADER_LOG=1 ./build/world/outcrop \
    --shot "planet-voxel-dam-$stage" --width 1920 --height 1080 \
    --frames 1 --capture "out/dam-$stage"
done
```

Open the three `frame_00000.png` files side by side. Look at the far bank as well as the hole. Did the water move downstream? Did the unedited bank change? The [capture script](scripts/voxel_proof.py) expands the exercise to a shore breach, tunnel and seepage pit. It needs Python and Pillow.

## A brief you can reuse

> Fix one failure in the dam sequence. First reproduce it at the three named cameras. Describe the physical quantity that should change and the one that should stay fixed. Add a regression test. Keep the seed, lighting and camera unchanged. Return the diff, test output, three full-size frames, shader diagnostics and one remaining uncertainty.

For a CPU-only exercise, try [world seed round trips](tests/world_seed.py). The script exports a manifest, opens it in a separate process and compares the simulated world. Change a single field and predict which measurements should move.

## What the numbers mean

[Release validation](VALIDATION.md) records this snapshot's test results and render checks. A CTest count measures registered checks in one configuration. The historical total across agent runs was never established. Some checks need a GPU, Blender or extra art. Skips are reported separately.

Tripo was one authoring tool for individual 3D models. The [asset cooker](scripts/cook_glb.py) handles ordinary glTF and Blender files. The [terrain cache](runtime/planet_tile_cache.hpp), [atmosphere](runtime/planet_weather_model.hpp), [ocean](runtime/planet_ocean.hpp) and [flight simulation](runtime/planet_runner.hpp) all run locally.
