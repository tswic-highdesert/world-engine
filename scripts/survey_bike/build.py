"""Run with blender -b -P scripts/survey_bike/build.py."""

from pathlib import Path
import sys
import bpy
from mathutils import Vector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import geometry
from materials import palette, PORTABLE
import front, chassis, cargo

OUT = HERE.parents[1] / "assets/vehicles/survey-bike"
OUT.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.filepaths.save_version = 0
root = geometry.obj("Survey Bike")
geometry.PARENT = root
for prop, default in [
    ("Port fork compression", 0.0),
    ("Starboard fork compression", 0.0),
    ("Sample case lift", 0.0),
    ("Kickstand deploy", 0.10),
]:
    root[prop] = default
    root.id_properties_ui(prop).update(min=0, max=1, soft_min=0, soft_max=1, default=default)
m = palette()
fixed = chassis.body(m, root)
chassis.rear(m, fixed)
front.build(m, root)
cargo.build(m, root)
scene = bpy.context.scene
scene.unit_settings.system = "METRIC"
scene.render.engine = "CYCLES"
bpy.context.view_layer.objects.active = root
root.select_set(True)
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == "VIEW_3D":
            space = area.spaces.active
            space.region_3d.view_distance = 2.85
            space.region_3d.view_location = (0, 0, 0.52)
            space.region_3d.view_rotation = Vector((1.8, 3.3, -0.92)).to_track_quat("-Z", "Y")
            space.shading.color_type = "MATERIAL"
            space.overlay.show_extras = False
bpy.context.view_layer.update()
bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "survey-bike.blend"), compress=True)
# Portable maps feed glTF directly. Blender keeps the additional Cycles
# edge wear, world-height soil and ambient oil treatment in its saved file.
for tree, bsdf, albedo, normal in PORTABLE:
    tree.links.new(albedo, bsdf.inputs["Base Color"])
    tree.links.new(normal, bsdf.inputs["Normal"])
bpy.ops.export_scene.gltf(
    filepath=str(OUT / "survey-bike.glb"),
    export_format="GLB",
    export_apply=True,
    export_extras=True,
    export_animations=False,
    export_yup=True,
)
