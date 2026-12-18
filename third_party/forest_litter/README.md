# Leaves Forest Ground

Dimitrios Savva photographed the leaf litter, and Dario Barresi processed the scan. Poly Haven distributes it under CC0. The bundled RGB color map is a PNG conversion of the original 1K diffuse JPEG. One tile spans approximately 1.26 metres in the source material.

- [Material and credits](https://polyhaven.com/a/leaves_forest_ground)
- [License](https://polyhaven.com/license)
- [Original files and checksums](https://api.polyhaven.com/files/leaves_forest_ground)

Original JPEG MD5 `6e9cd579b50046182663e3ab33681fc8`.

The creek uses a separate 2048 × 2048 material cooked from the registered 4096 × 4096 color, OpenGL normal, roughness and displacement scans. At 1.26 metres per tile, its texels represent 0.62 mm. The first BC3 layer holds litter color with roughness in alpha. The second holds tangent normal X in alpha, tangent normal Y in green and height in red and blue. The third holds mineral soil color with height in alpha. The complete mip chain occupies 16 MiB on the GPU.

Rob Tuytel created the CC0 Brown Mud scan. Its 2048 × 2048 diffuse and displacement maps span 1.30 metres. [Material and credits](https://polyhaven.com/a/brown_mud) · [Source files](https://api.polyhaven.com/files/brown_mud)

Rebuild from the project root with `python3 third_party/forest_litter/prepare.py`. This checks each source file against its pinned MD5. Then run `python3 scripts/generate_assets.py` to stage the cooked material beside the scene.
