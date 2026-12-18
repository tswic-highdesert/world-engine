"""CPU Cycles studio views. Use -- --preview for smaller lighting proofs."""

from math import cos
from pathlib import Path
import sys
import bpy
from mathutils import Vector

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "assets/vehicles/survey-bike"
bpy.ops.wm.open_mainfile(filepath=str(OUT / "survey-bike.blend"))
sys.path.insert(0, str(HERE))
from geometry import box
from front import STROKE, RAKE

root = bpy.data.objects["Survey Bike"]
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
preview = "--preview" in sys.argv
scene.cycles.samples = 5 if preview else 32
scene.cycles.use_denoising = True
scene.cycles.adaptive_threshold = 0.045
scene.cycles.max_bounces = 5
scene.cycles.diffuse_bounces = 2
scene.cycles.glossy_bounces = 3
scene.view_settings.view_transform = "AgX"
scene.render.resolution_x = 1440
scene.render.resolution_y = 920
scene.render.resolution_percentage = 42 if preview else 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
world = bpy.data.worlds.new("Studio ambient")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs[0].default_value = (0.39, 0.45, 0.52, 1)
bg.inputs[1].default_value = 0.45


def basalt():
    m = bpy.data.materials.new("Studio basalt")
    m.use_nodes = True
    t = m.node_tree
    p = t.nodes.get("Principled BSDF")
    p.inputs["Roughness"].default_value = 0.86
    geo = t.nodes.new("ShaderNodeNewGeometry")

    def noise(scale, detail):
        n = t.nodes.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        t.links.new(geo.outputs["Position"], n.inputs["Vector"])
        return n.outputs["Fac"]

    ramp = t.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.011, 0.013, 0.014, 1)
    ramp.color_ramp.elements[1].color = (0.054, 0.052, 0.049, 1)
    t.links.new(noise(2, 5), ramp.inputs[0])
    t.links.new(ramp.outputs[0], p.inputs["Base Color"])
    bump = t.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.23
    bump.inputs["Distance"].default_value = 0.0016
    t.links.new(noise(290, 3), bump.inputs["Height"])
    t.links.new(bump.outputs[0], p.inputs["Normal"])
    return m


stone = basalt()
box("Studio slab", (0, 0, -0.053), (200, 200, 0.104), stone, 0)
step_height = STROKE * cos(RAKE)
step = box(
    "Basalt travel gauge",
    (-0.644, -0.128, (step_height - 0.001) / 2),
    (0.39, 0.214, step_height + 0.001),
    stone,
    0.007,
)
step.hide_render = True


def look(ob, pt):
    ob.rotation_euler = (Vector(pt) - ob.location).to_track_quat("-Z", "Y").to_euler()


def light(name, pos, power, size, color, target, shape="DISK", width=None):
    data = bpy.data.lights.new(name, "AREA")
    data.energy = power
    data.shape = shape
    data.size = size
    data.color = color
    if width:
        data.size_y = width
    ob = bpy.data.objects.new(name, data)
    scene.collection.objects.link(ob)
    ob.location = pos
    look(ob, target)


light("High warm softbox", (-2, -2.4, 3.9), 390, 3.0, (1, 0.88, 0.75), (0, 0, 0.43))
light("Cool long rim", (0.8, 1.9, 2.5), 350, 2.8, (0.72, 0.84, 1), (0, 0, 0.56), "RECTANGLE", 0.85)
light("Rear strip", (2, -1.45, 1.95), 180, 1.9, (1, 0.90, 0.76), (0.45, 0, 0.50), "RECTANGLE", 0.55)
light("Front bounce", (-2.3, 0.25, 1.25), 95, 1.5, (0.94, 0.95, 1), (-0.55, 0, 0.43))
camera = bpy.data.objects.new("Studio camera", bpy.data.cameras.new("Studio lens"))
scene.collection.objects.link(camera)
scene.camera = camera
views = [
    ("survey-bike", (-2.55, -3.26, 1.47), (-0.035, 0, 0.525), 65, "PERSP"),
    ("side-profile", (0, -4.5, 0.76), (0, 0, 0.535), 2.34, "ORTHO"),
    ("rear-3q-case", (2.42, -2.90, 1.76), (0.479, 0, 0.566), 69, "PERSP"),
    ("dock-and-suspension", (-3.10, -2.65, 1.94), (0, 0, 0.59), 52, "PERSP"),
]
for name, pos, target, lens, projection in views:
    proof = name == "dock-and-suspension"
    if "--" in sys.argv:
        requested = [a for a in sys.argv[sys.argv.index("--") + 1 :] if not a.startswith("-")]
        if requested and name not in requested:
            continue
    root["Port fork compression"] = float(proof)
    root["Sample case lift"] = float(proof)
    root["Kickstand deploy"] = 1.0 if name == "survey-bike" else 0.10
    root.update_tag()
    step.hide_render = not proof
    camera.location = pos
    look(camera, target)
    camera.data.type = projection
    if projection == "PERSP":
        camera.data.lens = lens
    else:
        camera.data.ortho_scale = lens
    scene.render.filepath = str(
        (Path("/tmp") if preview else OUT) / (("survey-proof-" if preview else "") + name + ".png")
    )
    bpy.context.view_layer.update()
    bpy.ops.render.render(write_still=True)
