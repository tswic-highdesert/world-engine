# Rosette leaf scans

The room specimen uses five photographed leaves from ambientCG. Leaf Set 014 supplies the fine vein network and toothed margins of the young blades. Leaf Set 022 supplies the glossy intact, abraded and senescent blades. Both sets include color, tangent-space normals, roughness and opacity. Set 022 also includes photographed scattering. [Leaf Set 014](https://ambientcg.com/a/LeafSet014) · [Leaf Set 022](https://ambientcg.com/a/LeafSet022) · [CC0 license](https://docs.ambientcg.com/license/)

The four 4096 × 4096 JPEG atlases share a layout. Color and transmitted light use sRGB. Roughness and OpenGL normals use linear data. The fresh-leaf transmission is estimated from its pigment and vein contrast. The outline table records the left margin, traced midrib, right margin and vertical UV from petiole to tip for each specimen. The generator uses these profiles to fit the scans to the rosette's curled blades and shape their margins.

The prepared maps ship with the project for offline builds. To repeat the crop and color grade, extract both original 8K-JPG archives into one directory and run the following with Pillow and NumPy installed.

```sh
python third_party/rosette_leaves/prepare.py /path/to/extracted/scans
```

The native coast uses a 2048 × 2048, three-layer BC3 pack from the same four atlases, and a 512 × 512 color fallback for standard OBJ viewers. The 1024 × 1024 stem texture stores pigment in RGB and roughness in alpha. Rebuild these with `python scripts/prepare_rosette.py`.
