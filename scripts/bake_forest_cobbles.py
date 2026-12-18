"""Bake two embedded Namaqualand stones for the planetary forest floor.
Run from the project root with blender -b -P scripts/bake_forest_cobbles.py.
"""
import sys
from pathlib import Path
import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rock_meshes import ROOT, SOURCES, sculpt_at_scale, simplify, write_obj

source = "namaqualand_stones_01"
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(SOURCES / source / f"{source}.gltf"))
out = ROOT / "assets/rocks"
for name, width, x, z, sink in (("c", .71, 0, 0, .088), ("b", .32, .37, -.21, .045)):
    rock = bpy.data.objects[f"{source}_{name}"]
    sculpt_at_scale(rock, width)
    rock.location = (x, -z, -sink)
    bpy.context.view_layer.update()
    for lod, budget in enumerate((680, 108) if name == "c" else (310, 72)):
        obj = simplify(rock, budget, f"forest-cobble-{name}")
        path = out / f"forest-cobble-{name}-{lod}.obj"
        write_obj(path, [(obj, 0)], include_material=False)
