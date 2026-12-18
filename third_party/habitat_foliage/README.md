# Habitat foliage scans

Four fitted charts follow the growth axis of individual plant surfaces. The sedge blade and fern leaflet come from Poly Haven’s grass and fern scans. The canopy leaf and bell tepal use a leaf and a petal from its periwinkle scan. The species meshes supply the silhouette, attachment, growth stage and wear. These scans supply the smaller surface variation. [Grass Medium 02](https://polyhaven.com/a/grass_medium_02) · [Fern 02](https://polyhaven.com/a/fern_02) · [Periwinkle Plant](https://polyhaven.com/a/periwinkle_plant) · [Poly Haven CC0 license](https://polyhaven.com/license)

Both shipped sheets measure 1024 × 1024. Each quadrant contains a 496-pixel chart with eight pixels of replicated edge padding. In OpenGL order, the lower pair holds grass and fern, and the upper pair holds leaf and petal. The pigment sheet stores relative color and roughness. The surface sheet stores tangent-space normal X and Y and relative transmission. The periwinkle charts use measured transmitted color to estimate relative transmission. Grass and fern use reflected brightness as a thickness proxy. The renderer fades scan detail as leaves shrink on screen.

The native asset generator copies the finished sheets for offline use. To refit a chart, run the following from the repository root with NumPy, Pillow and network access on the first bake. The baker checks source files against the hashes in the manifest and rejects fitted charts that include background.

```sh
python3 third_party/habitat_foliage/prepare.py --cache build/foliage-scan-cache
python3 scripts/generate_assets.py
```
