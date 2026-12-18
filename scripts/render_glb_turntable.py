#!/usr/bin/env python3
"""Render a 4-angle headless Blender studio turntable strip for any .glb asset.

Usage:
  blender -b --factory-startup -P scripts/render_glb_turntable.py -- <in.glb> <out_dir> [--yaw-offset 90]

Default --yaw-offset 90 aligns Tripo GLB exports (+X front) so FRONT faces the true front.
Outputs: <out_dir>/<slug>-turntable.png (1920x480 labeled 4-panel strip) and prints mesh/texture stats.
"""
import math
import os
import sys
import bpy
from mathutils import Vector

argv = sys.argv
args = argv[argv.index("--") + 1:] if "--" in argv else []
if len(args) < 2:
    print("Usage: blender -b --factory-startup -P scripts/render_glb_turntable.py -- <in.glb> <out_dir> [--yaw-offset 90]")
    sys.exit(1)

glb_path = args[0]
out_dir = args[1]
yaw_offset = 90.0
if "--yaw-offset" in args:
    idx = args.index("--yaw-offset")
    yaw_offset = float(args[idx + 1])

raw_dir = os.path.join(out_dir, "raw")
os.makedirs(raw_dir, exist_ok=True)
slug = os.path.splitext(os.path.basename(glb_path))[0]

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb_path)

meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
if not meshes:
    print(f"ERROR: No meshes in {glb_path}")
    sys.exit(2)

verts = sum(len(o.data.vertices) for o in meshes)
tris = sum(sum(max(0, len(p.vertices) - 2) for p in o.data.polygons) for o in meshes)
imgs = len(bpy.data.images)
print(f"STATS {slug}: meshes={len(meshes)} verts={verts} tris={tris} images={imgs}")

bpy.context.view_layer.update()
min_v = Vector((1e9, 1e9, 1e9))
max_v = Vector((-1e9, -1e9, -1e9))
for o in meshes:
    for corner in o.bound_box:
        wc = o.matrix_world @ Vector(corner)
        min_v.x = min(min_v.x, wc.x); min_v.y = min(min_v.y, wc.y); min_v.z = min(min_v.z, wc.z)
        max_v.x = max(max_v.x, wc.x); max_v.y = max(max_v.y, wc.y); max_v.z = max(max_v.z, wc.z)

center = (min_v + max_v) * 0.5
size = max_v - min_v
radius = max(size.x, size.y, size.z) * 0.5
if radius < 1e-4:
    radius = 1.0

world = bpy.data.worlds.new("StudioWorld")
bpy.context.scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
if bg:
    bg.inputs[0].default_value = (0.14, 0.17, 0.20, 1.0)
    bg.inputs[1].default_value = 0.75


def add_light(name, ltype, loc, rot_target, energy, color, size_val=2.0):
    ld = bpy.data.lights.new(name=name, type=ltype)
    ld.energy = energy
    ld.color = color
    if ltype == "AREA":
        ld.size = size_val
    lo = bpy.data.objects.new(name=name, object_data=ld)
    bpy.context.collection.objects.link(lo)
    lo.location = loc
    lo.rotation_euler = (rot_target - loc).to_track_quat("-Z", "Y").to_euler()
    return lo


# Rotate lighting rig with yaw_offset so key light always hits the true front-3/4 face
def rot_xy(vec, deg):
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return Vector((vec.x * c - vec.y * s, vec.x * s + vec.y * c, vec.z))


d = radius * 3.5
add_light("Key", "AREA", center + rot_xy(Vector((d * 0.8, -d * 0.9, d * 0.8)), yaw_offset), center, 160.0 * (radius ** 2), (1.0, 0.97, 0.92), radius * 2.2)
add_light("Fill", "AREA", center + rot_xy(Vector((-d * 1.0, -d * 0.5, d * 0.3)), yaw_offset), center, 75.0 * (radius ** 2), (0.78, 0.90, 1.0), radius * 3.0)
add_light("Rim", "AREA", center + rot_xy(Vector((0.0, d * 1.1, d * 0.9)), yaw_offset), center, 110.0 * (radius ** 2), (0.85, 0.97, 1.0), radius * 2.5)
add_light("Bounce", "AREA", center + Vector((0.0, 0.0, -d * 0.9)), center, 35.0 * (radius ** 2), (0.70, 0.85, 0.90), radius * 3.0)

cam_data = bpy.data.cameras.new("Cam")
cam_data.lens = 55.0
cam_obj = bpy.data.objects.new("Cam", cam_data)
bpy.context.collection.objects.link(cam_obj)
bpy.context.scene.camera = cam_obj

scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 24
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 4
scene.cycles.diffuse_bounces = 2
scene.cycles.glossy_bounces = 2
scene.render.resolution_x = 480
scene.render.resolution_y = 480
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.view_settings.view_transform = "AgX"

cam_dist = radius * 3.65
views = [
    ("hero34", 35.0 + yaw_offset, 16.0),
    ("front", 0.0 + yaw_offset, 6.0),
    ("side", 90.0 + yaw_offset, 6.0),
    ("back", 180.0 + yaw_offset, 8.0),
]

# Optional shared distance for all angles. Keep foreground relief and the
# entire silhouette inside the square panels with space for their labels.
if "--fit" in args:
    corners = [o.matrix_world @ Vector(c) - center for o in meshes for c in o.bound_box]
    frame = math.tan(cam_data.angle / 2) * 0.84
    for _, az_deg, el_deg in views:
        az, el = math.radians(az_deg), math.radians(el_deg)
        outward = Vector((math.sin(az)*math.cos(el), -math.cos(az)*math.cos(el), math.sin(el)))
        right = Vector((math.cos(az), math.sin(az), 0))
        up = outward.cross(right)
        for p in corners:
            cam_dist = max(cam_dist, outward.dot(p) + max(abs(right.dot(p)), abs(up.dot(p))) / frame)

raw_paths = []
for vname, az_deg, el_deg in views:
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    vx = math.sin(az) * math.cos(el) * cam_dist
    vy = -math.cos(az) * math.cos(el) * cam_dist
    vz = math.sin(el) * cam_dist
    cam_obj.location = center + Vector((vx, vy, vz))
    cam_obj.rotation_euler = (center - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
    out_img = os.path.join(raw_dir, f"{slug}_{vname}.png")
    scene.render.filepath = out_img
    bpy.ops.render.render(write_still=True)
    raw_paths.append(out_img)

# Stitch 4 views into a single labeled strip (use system python3 if Blender lacks Pillow)
strip_path = os.path.join(out_dir, f"{slug}-turntable.png")
try:
    from PIL import Image, ImageDraw
    imgs_pil = [Image.open(p) for p in raw_paths]
    w, h = imgs_pil[0].size
    strip = Image.new("RGB", (w * 4, h))
    draw = ImageDraw.Draw(strip)
    for i, (im, lbl) in enumerate(zip(imgs_pil, ("3/4 HERO", "FRONT", "SIDE", "BACK"))):
        strip.paste(im, (i * w, 0))
        draw.rectangle([i * w + 10, 10, i * w + 108, 34], fill=(15, 22, 28))
        draw.text((i * w + 18, 16), lbl, fill=(225, 238, 245))
    strip.save(strip_path)
    print(f"STRIP {strip_path}")
except ImportError:
    import subprocess
    stitch_code = (
        "import sys; from PIL import Image, ImageDraw; "
        "paths = sys.argv[1:5]; out = sys.argv[5]; "
        "imgs = [Image.open(p) for p in paths]; w, h = imgs[0].size; "
        "strip = Image.new('RGB', (w*4, h)); draw = ImageDraw.Draw(strip); "
        "labels = ['3/4 HERO', 'FRONT', 'SIDE', 'BACK']; "
        "[strip.paste(im, (i*w, 0)) or draw.rectangle([i*w+10, 10, i*w+108, 34], fill=(15,22,28)) "
        "or draw.text((i*w+18, 16), lbl, fill=(225,238,245)) for i, (im, lbl) in enumerate(zip(imgs, labels))]; "
        "strip.save(out)"
    )
    res = subprocess.run(["python3", "-c", stitch_code, *raw_paths, strip_path], capture_output=True, text=True)
    if res.returncode == 0:
        print(f"STRIP {strip_path}")
    else:
        print(f"NOTE: stitch failed ({res.stderr.strip()}); raw views at {raw_dir}")

print(f"DONE {slug}")
