"""Blender stage of build_rocks.py. Input positions and lengths are metres."""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "third_party/namaqualand_rocks"


def sculpt_at_scale(obj, length):
    # Bake the imported transform before positioning the pivot at the footprint.
    obj.data.transform(obj.matrix_world)
    obj.matrix_world = Matrix.Identity(4)
    coords = np.array([v.co[:] for v in obj.data.vertices])
    low, high = coords.min(axis=0), coords.max(axis=0)
    pivot = (low + high) / 2
    pivot[2] = low[2]
    coords = (coords - pivot) * (length / max(high - low))
    obj.data.vertices.foreach_set("co", coords.astype(np.float32).ravel())
    obj.data.update()


def simplify(source, target, name):
    obj = source.copy()
    obj.data = source.data.copy()
    bpy.context.collection.objects.link(obj)
    obj.name = name
    # Each level starts from the scan so its silhouette and UVs do not inherit
    # the previous level's collapse error.
    decimate = obj.modifiers.new("Triangle budget", "DECIMATE")
    decimate.ratio = min(1, target / len(obj.data.polygons))
    decimate.use_collapse_triangulate = True
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=decimate.name)
    return obj


def silhouette_views(obj, length):
    # Fixed orthographic rays compare the same physical area across all LODs.
    center = sum((Vector(p) for p in obj.bound_box), Vector()) / 8
    corners = np.array(obj.bound_box)
    views = []
    for direction in ((.37, -1, .32), (1, .43, .51), (-.27, .24, 1)):
        normal = Vector(direction).normalized()
        right = normal.cross(Vector((0, 0, 1))).normalized()
        up = right.cross(normal)
        offsets = [(corners - center) @ axis for axis in (right, up)]
        extents = [np.linspace(min(values) - length * .01, max(values) + length * .01, 64)
                   for values in offsets]
        origin = center + normal * length * 2
        views.append(([origin + right * x + up * y for x in extents[0] for y in extents[1]],
                      -normal))
    return views


def silhouette_masks(obj, views):
    tree = BVHTree.FromObject(obj, bpy.context.evaluated_depsgraph_get())
    return [np.array([tree.ray_cast(point, direction)[0] is not None for point in origins])
            for origins, direction in views]


def write_obj(path, objects, *, include_material=True):
    vertex_base = corner_base = 1
    with path.open("w") as out:
        out.write("# Y up, metres\n")
        if include_material:
            out.write("mtllib rock.mtl\nusemtl rock\n")
        for obj, tile in objects:
            mesh = obj.data
            out.write(f"o {obj.name}\n")
            for vertex in mesh.vertices:
                x, y, z = obj.matrix_world @ vertex.co
                out.write(f"v {x:.8f} {z:.8f} {-y:.8f}\n")
            uv = mesh.uv_layers.active.data
            normals = mesh.corner_normals
            rotation = obj.matrix_world.to_quaternion()
            for loop in mesh.loops:
                u, v = uv[loop.index].uv
                out.write(f"vt {(u + tile % 2) * .5:.8f} {(v + tile // 2) * .5:.8f}\n")
                x, y, z = rotation @ normals[loop.index].vector
                out.write(f"vn {x:.7f} {z:.7f} {-y:.7f}\n")
            for face in mesh.polygons:
                if face.loop_total != 3:
                    raise ValueError(f"Non-triangle in {obj.name}")
                corners = [(mesh.loops[i].vertex_index + vertex_base, i + corner_base)
                           for i in face.loop_indices]
                out.write("f " + " ".join(f"{v}/{c}/{c}" for v, c in corners) + "\n")
            vertex_base += len(mesh.vertices)
            corner_base += len(mesh.loops)


def add_light(scene, name, offset, scale, power, size, color, target):
    light = bpy.data.lights.new(name, "AREA")
    light.energy = power * scale ** 2
    light.shape = "DISK"
    light.size = size * scale
    light.color = color
    obj = bpy.data.objects.new(name, light)
    scene.collection.objects.link(obj)
    obj.location = target + Vector(offset) * scale
    obj.rotation_euler = (target - obj.location).to_track_quat("-Z", "Y").to_euler()


def render_study(name, objects, output):
    scene = bpy.context.scene
    points = np.array([(obj.matrix_world @ v.co)[:] for obj, _ in objects
                       for v in obj.data.vertices])
    low, high = points.min(axis=0), points.max(axis=0)
    center = Vector((low + high) * .5)
    small = name == "pebbles"
    direction = Vector((.09, -1.0, .68 if small else .43)).normalized()
    rotation = (-direction).to_track_quat("-Z", "Y")
    right = rotation @ Vector((1, 0, 0))
    up = rotation @ Vector((0, 1, 0))
    horizontal, vertical = points @ right, points @ up
    width = max(np.ptp(horizontal), np.ptp(vertical) * 2.2) * 1.12
    center += right * ((min(horizontal) + max(horizontal)) / 2 - right.dot(center))
    center += up * ((min(vertical) + max(vertical)) / 2 - up.dot(center))
    cam = bpy.data.cameras.new("Orthographic study")
    cam.type = "ORTHO"
    cam.ortho_scale = width
    cam.clip_start = width * .005
    cam.clip_end = width * 20
    camera = bpy.data.objects.new(cam.name, cam)
    scene.collection.objects.link(camera)
    camera.location = center + direction * width * 3
    camera.rotation_euler = rotation.to_euler()
    scene.camera = camera
    bpy.ops.mesh.primitive_plane_add(size=width * 32)
    floor = bpy.context.object
    mat = bpy.data.materials.new("Graphite study floor")
    mat.diffuse_color = (.037, .044, .048, 1)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = mat.diffuse_color
    bsdf.inputs["Roughness"].default_value = .91
    floor.data.materials.append(mat)
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (.49, .58, .74, 1)
    scene.world.node_tree.nodes["Background"].inputs[1].default_value = .24
    add_light(scene, "Window", (-.65, -.43, 1.0), width, 74, .68, (1, .88, .74), center)
    add_light(scene, "Cool rim", (.50, .60, .66), width, 44, .55, (.79, .88, 1), center)
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 36
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = 1540, 700
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = -.3
    scene.render.filepath = str(output / f"{name}.png")
    bpy.ops.render.render(write_still=True)
    return width


def build_group(name, entries, tiles, output, render):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.world = bpy.data.worlds.new("Study")
    sources = {}
    for key in sorted({e["source"] for e in entries}):
        bpy.ops.import_scene.gltf(filepath=str(SOURCES / key / f"{key}.gltf"))
        sources.update({(key, obj.name): obj for obj in bpy.context.selected_objects})
    gallery = []
    records = []
    for e in entries:
        src = sources[e["source"], e["node"]]
        # Recipes may instantiate multiple sizes from the same source.
        master = src.copy()
        master.data = src.data.copy()
        bpy.context.collection.objects.link(master)
        sculpt_at_scale(master, e["length_m"])
        bpy.context.view_layer.update()
        views = silhouette_views(master, e["length_m"])
        reference = silhouette_masks(master, views)
        tile = tiles[e["source"]]
        lods = []
        for level, budget in enumerate(e["triangles"]):
            obj = simplify(master, budget, f"{e['name']}-lod{level}")
            filename = f"{obj.name}.obj"
            write_obj(output / filename, [(obj, tile)])
            masks = silhouette_masks(obj, views)
            overlap = min(np.sum(a & b) / np.sum(a | b) for a, b in zip(reference, masks))
            if not math.isfinite(overlap) or overlap < .90:
                raise ValueError(f"{obj.name} lost too much silhouette ({overlap:.1%} overlap)")
            lods.append({"mesh": filename, "triangles": len(obj.data.polygons),
                         "min_silhouette_iou": round(overlap, 4)})
            if level == 0:
                obj.location.x, obj.location.y = e["position_m"]
                obj.rotation_euler.z = math.radians(e["yaw_deg"])
                # Seat the irregular scan underside in a shallow bed for the
                # gallery. Individual placement meshes retain their foot pivot.
                heights = [v.co.z for v in obj.data.vertices]
                obj.location.z = -float(np.percentile(heights, 7 if name == "pebbles" else 3))
                gallery.append((obj, tile))
            else:
                bpy.data.objects.remove(obj, do_unlink=True)
        records.append({"name": e["name"], "longest_axis_m": e["length_m"], "lods": lods})
        bpy.data.objects.remove(master, do_unlink=True)
    for src in sources.values():
        bpy.data.objects.remove(src, do_unlink=True)
    bpy.context.view_layer.update()
    write_obj(output / f"{name}.obj", gallery)
    bpy.ops.outliner.orphans_purge(do_recursive=True)
    bpy.ops.file.pack_all()
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(output / f"{name}.blend"), compress=True)
    result = {"assets": records}
    if render:
        result["image_width_m"] = render_study(name, gallery, output)
    return result


def main():
    args = sys.argv[sys.argv.index("--") + 1:]
    recipe = json.loads(Path(args[0]).read_text())
    output = Path(args[1])
    keys = sorted({e["source"] for group in recipe.values() for e in group})
    tiles = {key: i for i, key in enumerate(keys)}
    report = {name: build_group(name, entries, tiles, output, "--render" in args)
              for name, entries in recipe.items()}
    (output / "catalog.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
