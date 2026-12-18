# Creek gravel and moss

Amal Kumar photographed and processed Ganges River Pebbles. Poly Haven distributes the scan under CC0. In the creek scene one tile spans 2.16 m. [Material](https://polyhaven.com/a/ganges_river_pebbles) · [Source JPEGs](https://api.polyhaven.com/files/ganges_river_pebbles) · [License](https://polyhaven.com/license)

The stone cushions use ambientCG's Moss 001 under CC0, at an authored 0.72 m per tile. The forest floor still uses Moss 002. [Material](https://ambientcg.com/view?id=Moss001) · [Source archive](https://ambientcg.com/get?file=Moss001_2K-JPG.zip) · [License](https://docs.ambientcg.com/license/)

The bundled atlas stores unmodified diffuse color in RGB and registered displacement in alpha. Each 2048-pixel tile has a 32-pixel periodic gutter for filtered sampling. To rebuild from the original downloads, use Python with Pillow.

```sh
python3 pack.py ganges_river_pebbles_diff_2k.jpg ganges_river_pebbles_disp_2k.jpg Moss001_2K-JPG.zip
```

The packer verifies both of Poly Haven's source MD5 hashes and the ambientCG archive SHA-256 before decoding.
