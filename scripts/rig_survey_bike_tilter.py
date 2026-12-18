"""Build the Survey Bike Tilter from its 49-piece Tripo segmentation.

blender -b --factory-startup --python-exit-code 1 -P scripts/rig_survey_bike_tilter.py
./cook-asset assets/vehicles/survey-bike/survey-bike-tilter-rigged.blend \
    --target-length 1.95 --lods 0,32000,16000 -o out/cooked/survey-bike-tilter-rigged.pbrbin

Measurements below use the source model's units, expressed as left, up, forward.
The exported scene uses metres and Blender Z-up. Render fixtures never enter exports.
"""
import math
import subprocess
import tempfile
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets/vehicles/survey-bike"
STEM = "survey-bike-tilter"
SOURCE = ASSETS / f"{STEM}-tripo-seg.glb"
OUTPUT = ASSETS / f"{STEM}-rigged"
TO_WORK = Matrix(((0, 1, 0), (0, 0, 1), (1, 0, 0))).to_4x4()
TO_BLENDER = Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0))).to_4x4()
AXLES = {
    "L": Vector((0.1370, -0.22525, 0.32811)),
    "R": Vector((-0.1370, -0.22530, 0.32810)),
    "rear": Vector((0.0, -0.21826, -0.32154)),
}
RAKE = Vector((0, 1, -0.405)).normalized()
# The headstock, transverse link pins, swingarm frame pin and sample dock
# were located in orthographic sections through the segmented hardware.
PIVOTS = {
    "Chassis": (None, None),
    "Steering": ("Chassis", (0, 0.158, 0.158)),
    "ParallelogramUpper": ("Steering", (0, -0.038, 0.291)),
    "ParallelogramLower": ("Steering", (0, -0.121, 0.296)),
    "FrontCarrierL": ("Steering", AXLES["L"]),
    "FrontWheelL": ("FrontCarrierL", AXLES["L"]),
    "FrontCarrierR": ("Steering", AXLES["R"]),
    "FrontWheelR": ("FrontCarrierR", AXLES["R"]),
    "RearSwingarm": ("Chassis", (0, -0.191, -0.131)),
    "RearWheel": ("RearSwingarm", AXLES["rear"]),
    "SamplePack": ("Chassis", (0, 0.114, -0.3625)),
}
GROUPS = {
    "Chassis": [4, 5, 11, 12, 17, 19, 21, 22, 23, 24, 25, 29, 31, 38, 40, 41, 42, 43, 45, 46, 47, 48],
    "Steering": [2, 9, 26, 27, 32],
    "ParallelogramUpper": [16, 18],
    "ParallelogramLower": [33, 34],
    "FrontCarrierR": [30],
    "RearSwingarm": [8, 20],
    "RearWheel": [3, 6, 13, 35, 36, 44],
    "SamplePack": [7, 10, 37, 39],
}


def activate(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def mesh_object(name, mesh):
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def coords(obj):
    values = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
    obj.data.vertices.foreach_get("co", values)
    return values.reshape(-1, 3)


def edit_copy(src, name):
    obj = mesh_object(name, src.data.copy())
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    return obj, bm


def finish(obj, bm):
    bm.normal_update()
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    if not len(obj.data.polygons):
        raise ValueError(f"Empty cut: {obj.name}")
    return obj


def cut_plane(bm, center, normal):
    bmesh.ops.bisect_plane(bm, geom=[*bm.verts, *bm.edges, *bm.faces], dist=1e-8,
                           plane_co=center, plane_no=normal, clear_inner=True)


def remove_loose(bm):
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")


def joined(objects, name):
    activate(objects[0])
    for obj in objects:
        obj.select_set(True)
    bpy.ops.object.join()
    objects[0].name = name
    return objects[0]


def repaired_wheel(source, side):
    """Reflect a clean 90-degree bottom sector through both cut planes.

    Reflections share *the same* cut-edge vertices. A rotational array here
    would mismatch individual knobs/spokes at the seam. Bisect interpolates UVs.
    """
    axle = AXLES[side]
    wheel, bm = edit_copy(source, f"Front tire, rotor and spokes {side}")
    # Remove UV-split duplicate positions before cutting. UVs live on face loops.
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-7)
    for normal in ((0, -1, 1), (0, -1, -1)):
        cut_plane(bm, axle, normal)
    # The fixed axle nut continues into this sector. Replace the hidden
    # bearing core with a round hub, retaining the original rotor and spokes.
    core = [face for face in bm.faces
            if math.hypot((face.calc_center_median()-axle).y, (face.calc_center_median()-axle).z) < .034]
    bmesh.ops.delete(bm, geom=core, context="FACES")
    for normal in (Vector((0, -1, 1)).normalized(), Vector((0, -1, -1)).normalized()):
        copies = bmesh.ops.duplicate(bm, geom=[*bm.verts, *bm.edges, *bm.faces])["geom"]
        for v in (g for g in copies if isinstance(g, bmesh.types.BMVert)):
            v.co -= 2 * (v.co - axle).dot(normal) * normal
        bmesh.ops.reverse_faces(bm, faces=[g for g in copies if isinstance(g, bmesh.types.BMFace)])
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=2e-7)
    remove_loose(bm)
    finish(wheel, bm)
    mat = source.data.materials[0]
    uv = sample_uv(source, axle + Vector((.021, -.024, 0)))
    hub = tube("Front wheel bearing", axle-Vector((.010, 0, 0)), axle+Vector((.010, 0, 0)), .0375, mat, uv)
    return joined([wheel, hub], f"Front tire, rotor and spokes {side}")


def largest_shell(bm):
    # Tripo UV chart edges can duplicate vertices. Weld positions without welding UVs.
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-7)
    unseen = set(bm.faces)
    shells = []
    while unseen:
        group = [unseen.pop()]
        for face in group:
            for edge in face.edges:
                for adjacent in edge.link_faces:
                    if adjacent in unseen:
                        unseen.remove(adjacent)
                        group.append(adjacent)
        shells.append(group)
    shells.sort(key=len, reverse=True)
    for shell in shells[1:]:
        bmesh.ops.delete(bm, geom=shell, context="FACES")
    remove_loose(bm)


def fender(source, side):
    """Cut the painted arch above the tire envelope at each transverse station."""
    axle = AXLES[side]
    v = coords(source)
    _, up, forward = (v - np.array(axle)).T
    radius = np.hypot(up, forward)
    width = np.abs(v[:, 0])
    # The unobstructed lower tire supplies its section including the outermost lugs.
    stations = np.linspace(0.097, 0.179, 83)
    tire_profile = [max(radius[(up < -abs(forward)) & (abs(width - s) < 0.002)], default=0.129)
                    for s in stations]
    out, bm = edit_copy(source, f"Bone-white front mudguard {side}")
    # Top radius at the crown of the curved fender, sampled along its sweep.
    angles = [-85, -78, -65, -50, -35, -25, -15, -5, 5, 15, 25, 35, 41]
    crown = [.179, .181, .186, .189, .190, .190, .1875, .183, .181, .178, .175, .174, .174]
    centers = np.array([face.calc_center_median()[:] for face in bm.faces])
    w = abs(centers[:, 0])
    h, z = (centers - np.array(axle))[:, 1:].T
    a = np.rad2deg(np.arctan2(z, h))
    r = np.hypot(h, z)
    edge = np.minimum(abs(w - .137) / .038, 1.12)
    shell_floor = np.interp(a, angles, crown) - .011 - .024 * edge**3
    mask = (a > -85) & (a < 41) & (r > shell_floor) & (r > np.interp(w, stations, tire_profile) + .0017)
    bmesh.ops.delete(bm, geom=[f for f, keep in zip(bm.faces, mask) if not keep], context="FACES")
    largest_shell(bm)
    return finish(out, bm)


def fork_end(source, side):
    # Outboard fork and axle bolt. Clip in the empty space between the fork and
    # rotor, then along the two arms where Tripo merged them into the tire.
    axle = AXLES[side]
    obj, bm = edit_copy(source, f"Outboard axle upright {side}")
    p = np.array([f.calc_center_median()[:] for f in bm.faces])
    _, h, z = (p - np.array(axle)).T
    outer = np.abs(p[:, 0])
    radial = np.hypot(h, z)
    fork = (abs(z + .405*h + .003) < (.013 + .008*np.maximum(0, 1-h/.055)))
    stay = (abs(z - .35*h + .019) < .011)
    nut = ((z/.024)**2 + ((h+.004)/.022)**2 < 1)
    keep = (fork | stay | nut) & (h > -.023) & (outer > .150) & (radial < .105)
    bmesh.ops.delete(bm, geom=[f for f, ok in zip(bm.faces, keep) if not ok], context="FACES")
    largest_shell(bm)
    cut_plane(bm, (0, -.158, 0), (0, -1, 0))
    remove_loose(bm)
    finish(obj, bm)
    obj.data.transform(Matrix.Translation((.007 if side == "L" else -.007, 0, 0)))
    return obj


def stay(name, points, radii, material, uv):
    """A continuous bent stay clears the sidewall before turning onto the fender."""
    points = [Vector(p) for p in points]
    vertices, faces = [], []
    count = 16
    for i, (p, radius) in enumerate(zip(points, radii)):
        direction = (points[min(i+1, len(points)-1)] - points[max(0, i-1)]).normalized()
        a = direction.cross(Vector((0, 0, 1))).normalized()
        b = direction.cross(a)
        for k in range(count):
            angle = math.tau*k/count
            vertices.append(p + radius*(math.cos(angle)*a + math.sin(angle)*b))
        if i:
            for k in range(count):
                n = (k+1) % count
                faces.append(((i-1)*count+k, (i-1)*count+n, i*count+n, i*count+k))
    faces.extend((tuple(reversed(range(count))), tuple(range(len(vertices)-count, len(vertices)))))
    me = bpy.data.meshes.new(name)
    me.from_pydata(vertices, [], faces)
    me.materials.append(material)
    layer = me.uv_layers.new()
    for data in layer.data:
        data.uv = uv
    for f in me.polygons:
        f.use_smooth = len(f.vertices)==4
    return mesh_object(name, me)


def tube(name, lo, hi, radius, material, uv_point):
    # Hidden ends of the stays have no source faces. Extend them with sleeves
    # sampled from a matching source texel, keeping the original PBR material.
    lo, hi = Vector(lo), Vector(hi)
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=radius, depth=(hi-lo).length)
    obj = bpy.context.object
    obj.name = name
    obj.data.transform(Matrix.Translation((lo+hi)/2) @ (hi-lo).to_track_quat("Z", "Y").to_matrix().to_4x4())
    obj.data.materials.append(material)
    for loop in obj.data.uv_layers.active.data:
        loop.uv = uv_point
    for face in obj.data.polygons:
        face.use_smooth = len(face.vertices) == 4
    return obj


def sample_uv(obj, point):
    poly = min(obj.data.polygons, key=lambda p: (p.center - Vector(point)).length_squared)
    layer = obj.data.uv_layers.active.data
    return sum((layer[i].uv for i in poly.loop_indices), Vector((0, 0))) / len(poly.loop_indices)


def plane_half(obj, point, normal, name):
    out, bm = edit_copy(obj, name)
    cut_plane(bm, point, normal)
    remove_loose(bm)
    return finish(out, bm)


def fit_guided_link(obj, side, upper):
    """Keep the scanned pivots and arm sections, and fit the outboard end to a slider.

    In the scan, the four diagonal arms terminate inside the two spinning hubs.
    In the rigid runtime hierarchy, each pair rolls together, while each carrier
    independently slides vertically. The two spaced guide eyes accommodate both.
    """
    root = np.array((.028, -.038) if upper else (.006, -.121))
    tip = np.array((.098, -.191) if upper else (.103, -.238))
    target = np.array((.089, -.061) if upper else (.089, -.142))
    axis = tip-root
    transverse = np.array((-axis[1], axis[0]))/np.linalg.norm(axis)
    axis_new = target-root
    transverse_new = np.array((-axis_new[1], axis_new[0]))/np.linalg.norm(axis_new)
    v = coords(obj).astype(float)
    xy = v[:, :2].copy()
    xy[:, 0] *= side
    delta = xy-root
    along = delta @ axis / (axis @ axis)
    across = delta @ transverse
    fitted = root + along[:, None]*axis_new + across[:, None]*transverse_new
    # Protect the central hinge and through-pin shared by the upper arms.
    weight = np.clip(along/.2, 0, 1)[:, None]
    xy += weight*(fitted-xy)
    v[:, 0] = side*xy[:, 0]
    v[:, 1] = xy[:, 1]
    v[:, 2] += np.clip(along, 0, 1)*(.307-(.280 if upper else .325))
    obj.data.vertices.foreach_set("co", v.astype(np.float32).ravel())
    obj.data.update()


def guided_suspension(parts, group):
    from mathutils.bvhtree import BVHTree
    yoke, spring = parts[2], parts[28]
    # The left spring, its eye, and an external hose are fused into the yoke.
    # The intact right spring supplies the opposite-side geometry and UVs.
    bvh = BVHTree.FromPolygons([v.co.copy() for v in spring.data.vertices],
                               [tuple(f.vertices) for f in spring.data.polygons], all_triangles=True)
    bm = bmesh.new()
    bm.from_mesh(yoke.data)
    scrap = []
    for face in bm.faces:
        p = face.calc_center_median()
        if p.y < -.135 or (p.y < -.094 and abs(p.x) > .053):
            scrap.append(face)
        elif p.x > .028 and -.113 < p.y < .038:
            _, _, _, distance = bvh.find_nearest(Vector((-p.x, p.y, p.z)))
            if distance < .009:
                scrap.append(face)
    bmesh.ops.delete(bm, geom=scrap, context="FACES")
    largest_shell(bm)
    finish(yoke, bm)

    metal = parts[18].data.materials[0]
    uv = sample_uv(parts[18], (.093, -.15, .3))
    for side, sign, upper, lower in (("L", 1, 18, 33), ("R", -1, 16, 34)):
        carrier = group["FrontCarrier"+side]
        for i, is_upper in ((upper, True), (lower, False)):
            fit_guided_link(parts[i], sign, is_upper)
        # The inner upright passes through the two arm eyes. Its foot is keyed
        # into the fixed axle bracket. Its standalone cylinders avoid tire faces.
        def rod(owner, name, a, b, radius):
            a = (sign*a[0], *a[1:])
            b = (sign*b[0], *b[1:])
            owner.append(tube(name+" "+side, a, b, radius, metal, uv))
        rod(carrier, "Sliding upright", (.089,-.221,.307), (.089,-.018,.307), .006)
        rod(carrier, "Axle bracket", (.089,-.218,.307), (.111,-.225,.328), .009)
        for link_name, height in (("ParallelogramUpper", -.061), ("ParallelogramLower", -.142)):
            rod(group[link_name], "Slide bearing", (.089,height-.011,.307), (.089,height+.011,.307), .011)
        for top in (True, False):
            shock = plane_half(spring, (0,-.081,0), (0,1 if top else -1,0),
                               f"Front shock {'spring' if top else 'eye'} {side}")
            # Stand the original textured spring on the carrier's vertical line
            # of travel. The lower eye rides a continuous polished piston rod.
            v = coords(shock)
            t = (.028-v[:, 1])/.128
            v[:, 0] = sign*(.053 - (v[:, 0] + .053 + .029*t))
            v[:, 2] -= .063*t
            if not top:
                v[:, 1] -= .055
            shock.data.vertices.foreach_set("co", v.ravel())
            if sign > 0:
                shock.data.flip_normals()
            shock.data.update()
            (group["Steering"] if top else carrier).append(shock)
        rod(carrier, "Shock piston", (.053,-.151,.223), (.053,-.041,.223), .0055)
        rod(carrier, "Lower shock mount", (.053,-.151,.223), (.089,-.209,.307), .008)
    bpy.data.objects.remove(spring, do_unlink=True)


def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.import_scene.gltf(filepath=str(SOURCE))
    parts = {int(o.name.split("_")[-1]): o for o in bpy.context.scene.objects if o.type == "MESH"}
    assert set(parts) == set(range(49))
    for obj in parts.values():
        obj.data.transform(TO_WORK @ obj.matrix_world)
        obj.parent = None
        obj.matrix_world = Matrix.Identity(4)
    # The generator doubled both side bottles. Retain the left pair and the
    # forward bottle on the right; the fourth position is an empty case dock.
    original = parts[39]
    parts[39] = plane_half(original, (0,0,-.3335), (0,0,1), "Right sample vial")
    bpy.data.objects.remove(original, do_unlink=True)
    group = {name: [parts[i] for i in GROUPS.get(name, [])] for name in PIVOTS}
    for i, side, sign in ((0, "L", 1), (1, "R", -1)):
        src = parts[i]
        group["FrontWheel"+side].append(repaired_wheel(src, side))
        carrier = group["FrontCarrier"+side]
        carrier.extend((fender(src, side), fork_end(src, side)))
        mat = src.data.materials[0]
        for n, (path, widths) in enumerate((
            ([(.166, -.169, .303), (.168, -.150, .296), (.177, -.130, .286),
              (.184, -.111, .280), (.184, -.086, .271), (.178, -.071, .267),
              (.163, -.061, .265)], [.009, .009, .008, .007, .006, .005, .004]),
            ([(.166, -.169, .330), (.168, -.146, .337), (.177, -.128, .345),
              (.184, -.109, .352), (.184, -.090, .362), (.179, -.077, .369),
              (.164, -.067, .373)], [.007, .006, .005, .0045, .0045, .004, .004]),
        )):
            path = [(sign*x, h, z) for x, h, z in path]
            uv = sample_uv(src, (sign*.164, -.162, .301))
            carrier.append(stay(f"Mudguard stay {side}.{n}", path, widths, mat, uv))
        bpy.data.objects.remove(src, do_unlink=True)
    # The inner right brake caliper is a separate fragment. Its partner was
    # fused into part 0. Recover its matching profile from the opposite side.
    mirror = mesh_object("Inboard brake caliper L", parts[30].data.copy())
    mirror.data.transform(Matrix.Diagonal((-1, 1, 1, 1)))
    mirror.data.flip_normals()
    # Give the axle hub and the inboard faces of the reconstructed spinning
    # rotor clearance. The caliper's mount remains inside the carrier knuckle.
    mirror.data.transform(Matrix.Translation((-.014, 0, 0)))
    parts[30].data.transform(Matrix.Translation((.010, 0, 0)))
    group["FrontCarrierL"].append(mirror)

    guided_suspension(parts, group)
    # Move the two small passenger pegs from the axle caps to the frame plates;
    # all four footrests remain fixed to the chassis as the swingarm pitches.
    for i, sign in ((42, 1), (43, -1)):
        parts[i].data.transform(Matrix.Translation((-.018*sign, .066, .217)))
    for i, sign in ((14, 1), (15, -1)):
        center = Vector((.040*sign, -.086, -.152))
        axis = Vector((0, 1, .43)).normalized()
        for top in (True, False):
            shock = plane_half(parts[i], center, axis if top else -axis,
                               f"Rear shock {'spring' if top else 'eye'} {i}")
            group["Chassis" if top else "RearSwingarm"].append(shock)
        mat = parts[i].data.materials[0]
        uv = sample_uv(parts[i], center)
        group["Chassis"].append(tube(f"Rear spring seat {i}", center-.002*axis, center+.002*axis, .017, mat, uv))
        group["RearSwingarm"].append(tube(f"Rear damper piston {i}", center-.012*axis, center+.027*axis, .005, mat, uv))
        bpy.data.objects.remove(parts[i], do_unlink=True)

    rear = joined(group["RearWheel"], "Rear tire, rim, hub motor and spokes")
    group["RearWheel"] = [rear]
    assigned = [o for objects in group.values() for o in objects]
    assert len(set(assigned)) == len(assigned)
    assert set(assigned) == {o for o in bpy.context.scene.objects if o.type == "MESH"}
    # Set the three contact patches on a common plane *before* cook normalization.
    ground = coords(rear)[:, 1].min()
    pivots = {name: Vector(p) for name, (_, p) in PIVOTS.items() if p is not None}
    for side in ("L", "R"):
        wheel = group["FrontWheel"+side][0]
        lift = float(ground - coords(wheel)[:, 1].min())
        for name in ("FrontWheel"+side, "FrontCarrier"+side):
            pivots[name].y += lift
            for obj in group[name]:
                obj.data.transform(Matrix.Translation((0, lift, 0)))
    lo = np.min([coords(o).min(axis=0) for o in assigned], axis=0)
    hi = np.max([coords(o).max(axis=0) for o in assigned], axis=0)
    center = Vector(((hi[0]+lo[0])/2, ground, (hi[2]+lo[2])/2))
    scale = 1.95 / float(hi[2]-lo[2])
    basis = TO_BLENDER @ Matrix.Scale(scale, 4) @ Matrix.Translation(-center)
    pivots["Chassis"] = center
    nodes = {}
    for name, (parent, _) in PIVOTS.items():
        p = basis @ pivots[name]
        node = bpy.data.objects.new(name, None)
        bpy.context.collection.objects.link(node)
        node.empty_display_type = "PLAIN_AXES"
        node.empty_display_size = .055
        node.parent = nodes.get(parent)
        node.location = p - (basis @ pivots[parent] if parent else Vector())
        nodes[name] = node
        for obj in group[name]:
            obj.data.transform(Matrix.Translation(-p) @ basis)
            obj.parent = node
            obj.location = (0, 0, 0)
    nodes["Steering"]["axis_engine"] = list(RAKE)
    bpy.context.view_layer.update()
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    for name in ("FrontWheelL", "FrontWheelR", "RearWheel"):
        obj = group[name][0]
        assert abs(coords(obj)[:, 2].min() + nodes[name].matrix_world.translation.z) < 2e-6
    activate(nodes["Chassis"])
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.region_3d.view_location = (0, 0, .68)
                space.region_3d.view_distance = 3.4
                space.region_3d.view_rotation = Vector((-2.8, 3.4, -1.4)).to_track_quat("-Z", "Y")
                space.shading.color_type = "TEXTURE"
    bpy.ops.wm.save_as_mainfile(filepath=str(OUTPUT.with_suffix(".blend")), compress=True)
    bpy.ops.export_scene.gltf(filepath=str(OUTPUT.with_suffix(".glb")), export_format="GLB",
                              export_yup=True, export_extras=True, export_animations=False)
    return nodes, group


def plain_material(name, color, roughness=.65):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def swept_clearance(wheel, fender):
    """Conservative shell clearance throughout a continuous revolution.

    Work in axle-local coordinates. Clip every triangle to transverse slabs.
    Convexity bounds tire radius above by linearly interpolated vertex radii.
    Projection on each guard triangle's radial direction bounds its radius below.
    A positive separation in every occupied slab proves clearance at all angles.
    """
    def profile(obj, outer, edges):
        mesh = obj.data
        mesh.calc_loop_triangles()
        faces = np.array([t.vertices[:] for t in mesh.loop_triangles])
        points = coords(obj)[faces].astype(float)
        axis = points[:, :, 0]
        yz = points[:, :, 1:]
        if outer:
            radial = np.linalg.norm(yz, axis=2)
        else:
            direction = yz.mean(axis=1)
            direction /= np.linalg.norm(direction, axis=1)[:, None]
            radial = np.sum(yz*direction[:, None, :], axis=2)
        xmin, xmax = axis.min(axis=1), axis.max(axis=1)
        result = []
        for lo, hi in zip(edges, edges[1:]):
            mask = (xmin <= hi) & (xmax >= lo)
            if not mask.any():
                result.append(-np.inf if outer else np.inf)
                continue
            a, r = axis[mask], radial[mask]
            b, t = np.roll(a, 1, axis=1), np.roll(r, 1, axis=1)
            values = [r[(a >= lo) & (a <= hi)]]
            for edge in (lo, hi):
                crosses = ((a-edge)*(b-edge)) < 0
                fraction = (edge-a[crosses])/(b-a)[crosses]
                values.append(r[crosses]+fraction*(t-r)[crosses])
            values = np.concatenate(values)
            result.append(values.max() if outer else values.min())
        return np.array(result)

    assert (wheel.matrix_world.translation-fender.matrix_world.translation).length < 1e-6
    width = coords(wheel)[:, 0]
    edges = np.arange(float(width.min())-.0005, float(width.max())+.001, .0005)
    gap = float(np.min(profile(fender, False, edges)-profile(wheel, True, edges)))
    if gap <= 0:
        raise ValueError(f"{fender.name} enters the swept tire envelope ({gap:.6f} m)")
    return gap


def wheel_marks(nodes, group):
    paint = plain_material("Verification chalk", (1.0, .32, .025))
    for name in ("FrontWheelL", "FrontWheelR", "RearWheel"):
        obj = group[name][0]
        radius = -float(coords(obj)[:, 2].min())
        for side in (1, -1):
            for offset in (-.008, 0, .008):
                # Three small marks on the sidewall. Ray casting seats each mark
                # on the actual rubber on both sides of the neutral wheel.
                origin = Vector((side, -.68*radius+offset, -.55*radius))
                hit, pos, norm, _ = obj.ray_cast(origin, Vector((-side, 0, 0)))
                if not hit:
                    raise ValueError(f"Missing sidewall on {name}")
                bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8)
                mark = bpy.context.object
                mark.name = "Verification chalk"
                mark.parent = nodes[name]
                mark.location = pos + .001*norm
                mark.rotation_euler = norm.to_track_quat("Z", "Y").to_euler()
                mark.scale = (.008, .011, .002)
                mark.data.materials.append(paint)


def stage():
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 960
    scene.render.resolution_y = 650
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    world = bpy.data.worlds.new("Verification studio")
    world.use_nodes = True
    world.node_tree.nodes.get("Background").inputs[0].default_value = (.55, .63, .75, 1)
    world.node_tree.nodes.get("Background").inputs[1].default_value = .6
    scene.world = world
    for pos, power, size in [((3, -3, 5), 420, 4), ((-3, -2, 3), 280, 3), ((1, 3, 4), 480, 3)]:
        bpy.ops.object.light_add(type="AREA", location=pos)
        obj = bpy.context.object
        obj.data.energy = power
        obj.data.shape = "DISK"
        obj.data.size = size
        obj.rotation_euler = (Vector((0, 0, .7)) - obj.location).to_track_quat("-Z", "Y").to_euler()
    bpy.ops.mesh.primitive_plane_add(size=200)
    floor = bpy.context.object
    floor.data.materials.append(plain_material("Studio floor", (.12, .15, .17)))
    bpy.ops.object.camera_add()
    camera = bpy.context.object
    camera.data.type = "ORTHO"
    scene.camera = camera
    return scene, floor, camera


def frame(camera, position, target, width):
    camera.location = position
    camera.rotation_euler = (Vector(target)-camera.location).to_track_quat("-Z", "Y").to_euler()
    camera.data.ortho_scale = width


def fit_camera(camera, group, extras=()):
    # Project real geometry so changes in rake, tilt or block height never crop
    # the hoop or a contact patch. Keep the exact same framing for the spin pair.
    bpy.context.view_layer.update()
    world_to_camera = camera.matrix_world.inverted()
    objects = [o for meshes in group.values() for o in meshes] + list(extras)
    spans = []
    for obj in objects:
        mat = np.array(world_to_camera @ obj.matrix_world)
        xy = coords(obj) @ mat[:2, :3].T + mat[:2, 3]
        spans.extend([xy.min(axis=0), xy.max(axis=0)])
    lo, hi = np.min(spans, axis=0), np.max(spans, axis=0)
    center = (hi + lo)*.5
    scene = bpy.context.scene
    aspect = scene.render.resolution_x / scene.render.resolution_y
    camera.data.ortho_scale = 1.12 * max(hi[0]-lo[0], aspect*(hi[1]-lo[1]))
    camera.location += camera.rotation_euler.to_matrix() @ Vector((*center, 0))


def tilt(nodes):
    # Match the runtime's two vertical carriers and its roll about forward.
    track = nodes["FrontWheelL"].matrix_world.translation.x - nodes["FrontWheelR"].matrix_world.translation.x
    roll = math.atan2(.15, track)
    for name in ("ParallelogramUpper", "ParallelogramLower"):
        nodes[name].rotation_euler.y = -roll
    nodes["FrontCarrierL"].location.z += .10
    nodes["FrontCarrierR"].location.z -= .05
    nodes["RearSwingarm"].rotation_euler.x = math.radians(8)


def verify(nodes, group):
    clearance = []
    for side in ("L", "R"):
        fender_obj = next(o for o in group["FrontCarrier"+side] if o.name.startswith("Bone-white"))
        gap = swept_clearance(group["FrontWheel"+side][0], fender_obj)
        print(f"{side} continuous swept fender clearance >= {1000*gap:.2f} mm")
        clearance.append(gap)
    wheel_marks(nodes, group)
    scene, floor, cam = stage()
    with tempfile.TemporaryDirectory(prefix="tilter-cycles-") as directory:
        temp = Path(directory)
        def render(i):
            bpy.context.view_layer.update()
            scene.render.filepath = str(temp/f"{i}.png")
            bpy.ops.render.render(write_still=True)
        # The first two panels share camera, light and contact surface.
        frame(cam, (3.3, -2.85, 1.99), (0, .02, .74), 2.68)
        fit_camera(cam, group)
        render(0)
        # Check world-space fender transforms and axle invariance as well as rendering them.
        fenders = [o for o in bpy.context.scene.objects if o.name.startswith("Bone-white")]
        still = [o.matrix_world.copy() for o in fenders]
        wheels = [nodes[n] for n in ("FrontWheelL", "FrontWheelR", "RearWheel")]
        axles = [o.matrix_world.translation.copy() for o in wheels]
        for wheel in wheels:
            wheel.rotation_euler.x = math.radians(45)
        render(1)
        assert all(o.matrix_world == old for o, old in zip(fenders, still))
        assert all((o.matrix_world.translation-old).length < 1e-7 for o, old in zip(wheels, axles))
        for wheel in wheels:
            wheel.rotation_euler.x = 0
        steering = nodes["Steering"]
        steering.rotation_mode = "QUATERNION"
        steering.rotation_quaternion = Quaternion(TO_BLENDER.to_3x3() @ RAKE, math.radians(22))
        frame(cam, (2.6, -3.8, 3.25), (0, 0, .72), 2.65)
        fit_camera(cam, group)
        render(2)
        steering.rotation_quaternion = Quaternion()
        tilt(nodes)
        bpy.context.view_layer.update()
        # Set three gauge blocks at the actual contact heights in this pose.
        floor.location.z = -.12
        blocks = []
        pad_mat = plain_material("Contact blocks", (.19, .23, .25))
        for name in ("FrontWheelL", "FrontWheelR", "RearWheel"):
            obj = group[name][0]
            verts = coords(obj)
            mw = np.array(obj.matrix_world)
            world = verts @ mw[:3, :3].T + mw[:3, 3]
            foot = world[world[:, 2].argmin()]
            height = foot[2] - floor.location.z
            bpy.ops.mesh.primitive_cube_add(size=1, location=(*foot[:2], floor.location.z+height/2))
            block = bpy.context.object
            block.dimensions = (.31, .50, height)
            block.data.materials.append(pad_mat)
            blocks.append(block)
        frame(cam, (1.55, -4.5, 1.62), (0, -.14, .68), 2.68)
        fit_camera(cam, group, blocks)
        cam.location += cam.rotation_euler.to_matrix() @ Vector((.075*cam.data.ortho_scale, 0, 0))
        render(3)
        # A side elevation in the suspension panel shows the rear motion that
        # the frontal view obscures. Draw the actual pivot and the neutral axle
        # vector against the posed wheel, using the same camera projection.
        from bpy_extras.object_utils import world_to_camera_view
        swing = nodes["RearSwingarm"]
        axle = nodes["RearWheel"].matrix_world.translation
        neutral_axle = axles[2]
        joint = swing.matrix_world.translation
        rear_mid = (joint + axle) / 2
        scene.render.resolution_x, scene.render.resolution_y = 520, 330
        frame(cam, rear_mid + Vector((3, 0, .13)), rear_mid, 1.13)
        render(4)
        def pixel(p):
            ndc = world_to_camera_view(scene, cam, p)
            return f"{round(ndc.x*520)},{round((1-ndc.y)*330)}"
        start, rest, posed = [pixel(p) for p in (joint, neutral_axle, axle)]
        subprocess.run(["magick", str(temp/"4.png"), "-fill", "none", "-stroke", "#273238",
                        "-draw", f"stroke-width 5 line {start} {rest}",
                        "-stroke", "#f3e7ce", "-draw", f"stroke-width 2 stroke-dasharray 6 5 line {start} {rest}",
                        "-stroke", "#ed993e", "-draw", f"stroke-width 3 line {start} {posed}",
                        "-resize", "240x", "-bordercolor", "#303b40", "-border", "2",
                        str(temp/"rear.png")], check=True)
        subprocess.run(["magick", str(temp/"3.png"), str(temp/"rear.png"), "-gravity", "southeast",
                        "-geometry", "+12+12", "-composite", str(temp/"3.png")], check=True)
        # Compose the full-resolution Cycles renders with ImageMagick. All
        # annotation lives in image margins and the paint belongs only to the fixture.
        minimum_mm = math.floor(min(clearance)*10000)/10
        titles = [("Neutral", "Three tire contact patches   /   orange wheel marks"),
                  ("Wheel spin", f"All axles +45°   /   fenders clear tread by ≥{minimum_mm:.1f} mm through 360°"),
                  ("Steering", "Headstock +22° about the raked axis"),
                  ("Tilt and suspension", "Left +100 mm   /   right −50 mm   /   swingarm +8°")]
        font = subprocess.check_output(["fc-match", "-f", "%{file}", "sans"], text=True)
        for i, (title, subtitle) in enumerate(titles):
            subprocess.run(["magick", "-size", "960x78", "xc:#1b2329", "-font", font,
                            "-fill", "#f4f0e6", "-pointsize", "27", "-annotate", "+24+34", title,
                            "-fill", "#c5cdd0", "-pointsize", "18", "-annotate", "+24+62", subtitle,
                            str(temp/f"{i}.png"), "-append", str(temp/f"panel{i}.png")], check=True)
        subprocess.run(["magick", "montage", *[str(temp/f"panel{i}.png") for i in range(4)],
                        "-tile", "2x2", "-geometry", "+2+2", "-background", "#313c40",
                        str(ASSETS/f"{STEM}-rig-verify.png")], check=True)


if __name__ == "__main__":
    verify(*build())
