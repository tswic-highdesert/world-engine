# World Engine model library

The current Cliff Runner ships with the viewer. Its body, tail, fur data, wings and six texture maps are in [assets/creatures/cliff-runner](assets/creatures/cliff-runner). Launch `./world --shot planet-runner-ground` for a close look.

[![Cliff Runner on the rock shelf](docs/images/runner-ground.jpg)](docs/images/runner-ground.jpg)

## Choose what to download

Run the [installer](scripts/models.py) from the repository root with Python 3.9 or newer. It uses the standard library. For a first visit to the reef, run

```sh
python3 scripts/models.py underwater
./world --shot ocean-reef
```

For the complete model library, run

```sh
python3 scripts/models.py all
```

The 13 archives total **3.21 GB**. The files occupy **3.34 GB** unpacked, in addition to the checkout. Allow 4 GB of free space for installation alone. Downloads stop once the files are installed. You can disconnect before launching the viewer.

| Pack | Download | Contents |
| --- | ---: | --- |
| `abyssal-vents` | 327 MB | Deep-sea fauna, minerals and vents |
| `characters` | 101 MB | Hero, hair, eyes and modular outfits |
| `desert` | 368 MB | Dune wildlife, salt formations and succulents |
| `highlands` | 411 MB | Alpine animals, rocks and plants |
| `jungle` | 397 MB | Jungle wildlife, plants and basalt landmarks |
| `kelp-canyon` | 318 MB | Kelp, canyon life and rock formations |
| `micro-world` | 27 MB | Close-up stone, bark, salt and fungus |
| `riparian-coast` | 358 MB | Riverbank and coastal species |
| `sources` | 136 MB | Six editable Blender scenes and two Cliff Runner GLBs |
| `trees` | 143 MB | Three landmark trees and their placement data |
| `underwater` | 229 MB | Reef animals and coral |
| `vehicles` | 38 MB | Survey Bike, segmented geometry and tilting rig |
| `woodland` | 357 MB | Forest animals, plants, logs and fungi |

Use several names together, such as `python3 scripts/models.py characters vehicles`. Run `./world --shot human` to walk or `./bike-demo` to ride. The bike script requires Blender on your PATH to convert the model on first use. With the supplemental motion capture database absent, the human uses the included animations.

## Offline installation and updates

Download ZIPs from the [model release](https://github.com/tswic-highdesert/world-engine/releases/tag/models-v1) on another machine and copy them into one directory. Run `python3 scripts/models.py --from-dir /path/to/archives jungle trees` with your chosen names. The installer checks the archive and each file against [SHA-256 hashes](scripts/models.json). It ignores unlisted entries and stops if an existing model differs. Move local edits aside before reinstalling. Repeat the command to recover missing files.

The tree pack seeds `assets/world-props.json` from the [example layout](assets/world-props.example.json) if no local layout exists. Rerun CMake after installing packs to enable their integration tests. The `./world` launcher does this automatically.

## Edit the models

The biome packs contain editable glTF files beside the converted `.pbrbin` files. The [general importer](scripts/cook_glb.py) accepts Blender scenes and glTF. For the Cliff Runner, see the [body baker](scripts/cook_tripo_runner.py) and [procedural wing builder](scripts/build_runner_wings.py). The [wardrobe tool](scripts/cook_human_wardrobe.py) uses the mannequin from `sources`. The [micro specimen generator](scripts/cook_micro_specimens.py) includes source attribution and recipes for the five small props.

Original models and textures, including the Tripo models, are licensed under [GPLv3 only](LICENSE). External scans and animation clips keep their [original terms](THIRD_PARTY.md).
