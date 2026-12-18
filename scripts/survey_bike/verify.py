"""Exercise Blender controls and compare the exported asset after a clean import."""

from pathlib import Path
import json, struct, sys
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from front import AXIS, STROKE

OUT = HERE.parents[1] / "assets/vehicles/survey-bike"
bpy.ops.wm.open_mainfile(filepath=str(OUT / "survey-bike.blend"))
root = bpy.data.objects["Survey Bike"]


def get(name):
    return bpy.data.objects[name]


def setprop(name, value):
    root[name] = value
    root.update_tag()
    bpy.context.view_layer.update()


def points(ob):
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = ev.to_mesh()
    try:
        coords = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", coords)
        matrix = np.asarray(ev.matrix_world)
        return coords.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
    finally:
        ev.to_mesh_clear()


def bounds(objects):
    low = np.full(3, np.inf)
    high = -low
    for ob in objects:
        if ob.type in ("MESH", "CURVE"):
            p = points(ob)
            low = np.minimum(low, p.min(axis=0))
            high = np.maximum(high, p.max(axis=0))
    return np.array([low, high])


def close(a, b, tol=0.0001):
    np.testing.assert_allclose(a, b, rtol=0, atol=tol)


def pos(name):
    return np.array(get(name).matrix_world.translation)


def bvh(ob):
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = ev.to_mesh()
    try:
        return BVHTree.FromPolygons(
            [ev.matrix_world @ v.co for v in mesh.vertices], [list(p.vertices) for p in mesh.polygons]
        )
    finally:
        ev.to_mesh_clear()


assert root.parent is None
rest = bounds(root.children_recursive)
dims = rest[1] - rest[0]
assert 2.02 < dims[0] < 2.10 and abs(rest[0, 2]) < 0.002 and 0.70 < dims[1] < 0.80 and 1.0 < dims[2] < 1.12, (
    rest,
    dims,
)
print("Rest XYZ bounds (m)", rest.tolist(), "dimensions", dims.tolist())
# Compare the actual evaluated tread against the lamp, structure and fork armor.
fixed_parts = (
    "Main alloy casting",
    "Pressed belly pan",
    "Faceted load-bearing cheek",
    "Steering pivot boss",
    "Pressed brow armor",
    "Headstock reinforcement",
    "Cast lamp surround",
    "Sealed headlamp binnacle",
    "Lamp gaiter",
    "Halogen reflector",
    "Fluted amber glass",
    "Forged steering yoke",
    "Louver recess",
)
obstacles = {ob.name: bvh(ob) for ob in root.children_recursive if ob.name.startswith(fixed_parts)}
housing = obstacles["Sealed headlamp binnacle"]
assert housing.overlap(obstacles["Pressed brow armor"])
assert any(
    housing.overlap(bvh(ob)) for ob in root.children_recursive if ob.name.startswith("Forged steering yoke")
)
for label, other in [("Port", "Starboard"), ("Starboard", "Port")]:
    prop = label + " fork compression"
    wheel = label + " front wheel | rounded carcass"
    opposite = other + " front wheel | rounded carcass"
    p, o = pos(wheel), pos(opposite)
    boot = get(label + " gaiter")
    top = np.array(boot.matrix_world.translation)
    rest_length = np.linalg.norm(np.asarray(boot.matrix_world.to_3x3())[:, 2]) * 0.177
    for t in np.linspace(0, 1, 9):
        setprop(prop, t)
        close(pos(wheel) - p, np.array(AXIS) * STROKE * t)
        close(pos(opposite), o)
        close(np.array(boot.matrix_world.translation), top)
        current_length = np.linalg.norm(np.asarray(boot.matrix_world.to_3x3())[:, 2]) * 0.177
        close(rest_length - current_length, STROKE * t)
        close(get(other + " gaiter").scale.z, 1)
        for part in (wheel, label + " front wheel | keyed off-road blocks"):
            tread = bvh(get(part))
            for name, obstacle in obstacles.items():
                assert not tread.overlap(obstacle), f"{part} intersects {name} at {t}"
    setprop(prop, 0.0)
    print(label, "65 mm travel, 25 degrees, gaiter shortens 65 mm, opposite wheel stationary")
left = bounds([get("Port front wheel | rounded carcass")])
right = bounds([get("Starboard front wheel | rounded carcass")])
close(right[0, 1] - left[1, 1], 0.088)
close(pos("Rear wheel | rounded carcass")[0] - pos("Port front wheel | rounded carcass")[0], 1.36)
mudguard = bvh(get("Crown-formed rear mudguard"))
mounts = [bvh(ob) for ob in root.children_recursive if ob.name.startswith("Inner fender mounting web")]
assert len(mounts) == 4
for part in ("Rear wheel | rounded carcass", "Rear wheel | keyed off-road blocks"):
    rear_tire = bvh(get(part))
    assert all(not rear_tire.overlap(piece) for piece in [mudguard, *mounts]), part
for ob in root.children_recursive:
    if ob.name.startswith(("Helical load spring", "Shock reservoir", "Spring seat")):
        assert not mudguard.overlap(bvh(ob)), f"Fender fouls {ob.name}"
print("Both front tires clear chassis and lamps through travel. Rear fender clears tire and shocks.")
print("Wheelbase 1.36 m, measured sidewall gap", right[0, 1] - left[1, 1])
carrier = get("Sample case carrier")
initial = pos(carrier.name)
case_obs = carrier.children_recursive
rail_ob = get("Continuous recovery hoop")
rail = bvh(rail_ob)
rail_points = points(rail_ob)
case_low, case_high = bounds(case_obs)
# Every rail face clears the case footprint. This proves continuous vertical
# extraction, including positions between the sampled driver checks below.
for face in rail_ob.data.polygons:
    xy = rail_points[list(face.vertices), :2]
    assert ((xy.max(axis=0) < case_low[:2] - 0.001) | (xy.min(axis=0) > case_high[:2] + 0.001)).any(), (
        "Rail enters case lift prism"
    )
# Compare mirrored rings from opposite ends without assuming their vertex order.
tree = KDTree(len(rail_points))
for i, p in enumerate(rail_points):
    tree.insert(p, i)
tree.balance()
assert all(tree.find((x, -y, z))[2] < 0.0002 for x, y, z in rail_points)
grip = rail_points[(rail_points[:, 2] > case_high[2]) & (abs(rail_points[:, 1]) < 0.145)]
assert len(grip) and np.ptp(grip[:, 1]) > 0.26 and grip[:, 0].min() > case_high[0]
for sign in (-1, 1):
    side_run = rail_points[(rail_points[:, 1] * sign > 0.175) & (rail_points[:, 2] < 0.886)]
    assert np.ptp(side_run[:, 0]) > 0.32
print("Rail is symmetric about Y=0, rear grip spans the case width, both side runs clear the lift prism")
for t in np.linspace(0, 1, 11):
    setprop("Sample case lift", float(t))
    close(pos(carrier.name) - initial, (0, 0, 0.265 * t))
    assert all(not rail.overlap(bvh(ob)) for ob in case_obs if ob.type == "MESH"), f"Case fouls rail at {t}"
assert bounds(case_obs)[0, 2] > bounds(get("Recovery deck").children_recursive)[1, 2]
setprop("Sample case lift", 0.0)
print("265 mm vertical case lift, rail clear at 11 positions")
hinge = pos("Port kickstand hinge")
setprop("Kickstand deploy", 0)
stowed = bounds([get("Wide mud foot")])[0, 2]
setprop("Kickstand deploy", 1)
foot = bounds([get("Wide mud foot")])[0, 2]
close(hinge, pos("Port kickstand hinge"))
assert stowed > 0.15 and abs(foot) < 0.015, (stowed, foot)
setprop("Kickstand deploy", 0.1)
print("Kickstand foot height stowed/deployed", stowed, foot)
images = [im for im in bpy.data.images if im.type == "IMAGE" and im.source == "FILE"]
assert len(images) >= 27 and all(i.packed_file for i in images)
glb = OUT / "survey-bike.glb"
with glb.open("rb") as file:
    assert file.read(4) == b"glTF"
    file.seek(12)
    n, kind = struct.unpack("<II", file.read(8))
    doc = json.loads(file.read(n))
triangles = 0
for node in doc["nodes"]:
    if "mesh" in node:
        for primitive in doc["meshes"][node["mesh"]]["primitives"]:
            assert primitive.get("mode", 4) == 4
            triangles += doc["accessors"][primitive["indices"]]["count"] // 3
size_mib = glb.stat().st_size / 2**20
print(f"Exported GLB: {triangles:,} triangles, {size_mib:.2f} MiB")
assert triangles <= 160_000 and size_mib <= 18
assert all("bufferView" in im and "uri" not in im for im in doc["images"])
assert all("uri" not in buff for buff in doc["buffers"])
assert (
    sum(
        "normalTexture" in m
        and "metallicRoughnessTexture" in m["pbrMetallicRoughness"]
        and "baseColorTexture" in m["pbrMetallicRoughness"]
        for m in doc["materials"]
    )
    >= 9
)
print("Packed Blender images", len(images), "embedded GLB images", len(doc["images"]))
parents = {o.name: o.parent.name for o in root.children_recursive}
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(glb))
root = get("Survey Bike")
assert all(get(k).parent.name == v for k, v in parents.items())
close(bounds(root.children_recursive), rest, 0.001)
print("GLB round-trip hierarchy", len(parents), "nodes; rest bounds match within 1 mm")
print("PASS")
