#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["numpy==2.5.5", "pillow==13.0.0"]
# ///
"""Cook Desert CWEPBR1 specimens. Use --validate to check the installed catalog."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cook_highlands_assets import ANIMAL, CLIFF, FINISH, PLANT, ROCK
from cook_woodland_assets import ROOT, Specimen, run_catalog

BASE = ROOT / "assets/desert"
# Matte desert finishes for Batch B: dusty waxy cactus cuticle and the
# hairy silver-olive saltbush leaf, kept rougher than the highland succulents.
BARREL = (.46, .80, .80)
SALTBUSH = (.62, .90, .84)
# Dull darkling-beetle elytra and dry pebbled lizard scales.
CARAPACE = (.34, .80, .90)
SCALES = (.42, .84, .86)

ASSETS = {
    "amber-resin-barrel-succulent": Specimen("Y", 1.1, PLANT, "succulent", finish=BARREL),
    # Fauna specimen meshes: static reference sculpts for future desert rigs.
    "armored-dune-burrower": Specimen("Z", .95, ANIMAL, "scutes", finish=FINISH["scutes"]),
    "carapace-sand-beetle": Specimen("Z", .14, ANIMAL, "carapace", finish=CARAPACE),
    "crimson-edge-desert-rosette": Specimen("X", .78, PLANT, "succulent", finish=FINISH["succulent"]),
    "desert-bottle-trunk-caudex": Specimen("Y", 2.2, (32000, 14500, 6500), "deadwood",
                                          reconnect=(1424,), finish=FINISH["deadwood"]),
    "desert-ventifact-boulder-cluster": Specimen("X", 2.4, ROCK, "basalt", finish=FINISH["basalt"]),
    "desert-yardang-arch": Specimen("Y", 8., CLIFF, "sandstone", finish=FINISH["brine"]),
    "desiccated-saltbush-scrub": Specimen("X", 1.6, PLANT, "shrub", discard=(34, 35), finish=SALTBUSH),
    "dune-strider-skimmer": Specimen("Y", 1.1, ANIMAL, "fur", finish=FINISH["fur"]),
    "evaporite-basalt-mesa-outcrop": Specimen("Y", 9., CLIFF, "basalt", finish=FINISH["basalt"]),
    "glass-fulgurite-cluster": Specimen("Y", .75, ROCK, "glass", finish=(.18, .76, .92)),
    "gnarled-dryland-thorn-tree": Specimen("Y", 4.6, (40000, 17500, 6500), "deadwood", finish=FINISH["deadwood"]),
    "ribbed-columnar-xerophyte": Specimen("Y", 3.2, PLANT, "succulent", finish=FINISH["succulent"]),
    "salt-crust-crystal-cluster": Specimen("X", .80, ROCK, "brine", finish=FINISH["brine"]),
    "sun-crested-desert-reptile": Specimen("Z", .62, ANIMAL, "scales", finish=SCALES),
    "wind-carved-hoodoo-spire": Specimen("Y", 7.5, CLIFF, "sandstone", finish=FINISH["brine"]),
}

if __name__ == "__main__":
    run_catalog(BASE, ASSETS, Path(__file__).resolve())
