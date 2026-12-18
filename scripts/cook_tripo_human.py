#!/usr/bin/env python3
"""Fit and cook the Tripo street scan on the animated 22-joint human rig."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retarget_human_asset import activate, launch, read_meshes, save_asset, template

ROOT = Path(__file__).resolve().parents[1]


def coordinates(mesh):
    import numpy as np
    xyz = np.empty((len(mesh.vertices), 3), np.float32)
    mesh.vertices.foreach_get("co", xyz.ravel())
    return xyz


def orient(obj):
    """Recover the lateral axis from both arms, sign it with shoe and nose projections."""
    import numpy as np
    from mathutils import Matrix, Vector
    v = coordinates(obj.data)
    z = (v[:, 2] - v[:, 2].min()) / np.ptp(v[:, 2])
    section = v[(z > .51) & (z < .54), :2]
    lateral = np.linalg.eigh(np.cov(section.T))[1][:, -1]
    forward = np.array([-lateral[1], lateral[0]])
    projection = v[:, :2] @ forward
    def extent(mask):
        return np.percentile(projection[mask], [2, 98]).mean()
    shoe = extent(z < .035) - extent((z > .08) & (z < .1))
    nose = extent((z > .89) & (z < .91)) - extent((z > .96) & (z < .98))
    if shoe * nose <= 0:
        raise ValueError("Toe and nose disagree on scan orientation")
    forward *= np.sign(shoe)
    angle = -math.pi / 2 - math.atan2(forward[1], forward[0])
    rotation = Matrix.Rotation(angle, 4, "Z")
    pelvis = v[(z > .48) & (z < .51)]
    pelvis = pelvis[np.abs((pelvis[:, :2] - np.median(pelvis[:, :2], axis=0)) @ lateral)
                    < .12 * np.ptp(v[:, 2])]
    center = (pelvis.max(axis=0) + pelvis.min(axis=0)) / 2
    center[2] = v[:, 2].min()
    obj.data.transform(Matrix.Scale(1.80 / float(np.ptp(v[:, 2])), 4) @ rotation
                       @ Matrix.Translation(-Vector(center)))
    print(f"Aligned nose and toes by {math.degrees(angle):.2f} degrees; height 1.800 m")


def fit_rig(obj, rig):
    """Use joint-level scan slices and the template's roll about each bone axis."""
    import bpy
    import numpy as np
    from mathutils import Vector
    xyz = coordinates(obj.data)
    def section(z, lower, upper, side=1, front=None):
        x = xyz[:, 0] * side
        ring = xyz[(abs(xyz[:, 2] - z) < .012) & (x >= lower) & (x <= upper)]
        if front is not None:
            ring = ring[ring[:, 1] <= np.quantile(ring[:, 1], front)]
        if len(ring) < 3:
            raise ValueError(f"Empty anatomy section at {z} m")
        center = np.percentile(ring, [3, 97], axis=0).mean(axis=0)
        return Vector((center[0], center[1], z))
    joints = {}
    def chain(names, points):
        joints.update(zip(names, zip(points, points[1:])))
    core = ["hips", "spine", "spine1", "spine2", "neck", "head"]
    centers = [section(z, -.14, .14) for z in (.89, 1.04, 1.18, 1.32, 1.505, 1.555, 1.79)]
    centers[-1].z = 1.80
    chain(core, centers)
    for side, sign in (("l", 1), ("r", -1)):
        def limb(z, low, high, front=None):
            return section(z, low, high, sign, front)
        shoulder = limb(1.445, .14, .236)
        clavicle = centers[4].copy()
        clavicle.x, clavicle.z = sign * .035, 1.455
        chain([s+"_"+side for s in ("shoulder", "upper_arm", "forearm", "hand")],
              [clavicle, shoulder, limb(1.173, .225, .38), limb(.931, .34, .48),
               limb(.775, .36, .49)])
        chain([s+"_"+side for s in ("thigh", "shin", "foot", "toe")],
              [limb(.91, .035, .17), limb(.476, .03, .23), limb(.106, .06, .24),
               limb(.043, .08, .25, .38), limb(.026, .08, .25, .08)])
    activate(rig)
    bpy.ops.object.mode_set(mode="EDIT")
    for b in rig.data.edit_bones:
        b.use_connect = False
    for name, (head, tail) in joints.items():
        b = rig.data.edit_bones[name]
        original = b.matrix.to_quaternion()
        swing = (b.tail - b.head).rotation_difference(tail - head)
        b.head, b.tail = head, tail
        b.align_roll(swing @ (original @ Vector((0, 0, 1))))
    bpy.ops.object.mode_set(mode="OBJECT")


def weight_scan(obj, rig):
    import bpy
    import numpy as np
    from cook_glb import bone_region
    activate(rig)
    obj.select_set(True)
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    bones = list(rig.data.bones)
    groups = [obj.vertex_groups.get(b.name) or obj.vertex_groups.new(name=b.name) for b in bones]
    xyz = coordinates(obj.data)
    # Squared distances to finite bone segments. Limit the joint-end plateau so
    # a disconnected shoe or patch follows its nearest segment through a bend.
    distance = []
    for bone in bones:
        a, b = np.array(bone.head_local), np.array(bone.tail_local)
        axis = b - a
        along = np.clip((xyz-a) @ axis / (axis @ axis), .12, .88)
        distance.append(np.sum((xyz-a-along[:, None]*axis)**2, axis=1))
    scores = 1 / (np.array(distance).T + .024**2)**3
    missing = 0
    for v in obj.data.vertices:
        if any(g.weight > 1e-6 for g in v.groups):
            continue
        missing += 1
        row = scores[v.index]
        best = np.argsort(row)[-4:]
        for i, w in zip(best, row[best] / row[best].sum()):
            groups[i].add([v.index], w, "REPLACE")
    activate(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.object.vertex_group_smooth(group_select_mode="ALL", factor=.42, repeat=3)
    bpy.ops.object.mode_set(mode="OBJECT")
    obj["cwe_body_region_encoding"] = "index"
    attr = obj.data.attributes.new("_BODY_REGION", "INT", "POINT")
    for v in obj.data.vertices:
        weights = sorted(((g.weight, g.group) for g in v.groups if g.weight > 0), reverse=True)
        for _, i in weights:
            obj.vertex_groups[i].remove([v.index])
        best = weights[:4]
        # Follow the jaw from the low chin to the rear of the skull. Blend
        # the neck below this plane so neighbouring vertices turn together.
        front = max(0., min(1., (-v.co.y - .035) / .049))
        jaw = 1.565 - .037 * front
        blend = max(0., min(1., (v.co.z - jaw + .021) / .021))
        if blend > 0.:
            head = obj.vertex_groups["head"].index
            mixed = {i: w*(1.-blend) for w, i in weights}
            mixed[head] = mixed.get(head, 0.) + blend
            best = sorted(((w, i) for i, w in mixed.items() if w > 0.), reverse=True)[:4]
        total = sum(w for w, i in best)
        if not total:
            raise ValueError(f"Unbound vertex {v.index}")
        for w, i in best:
            obj.vertex_groups[i].add([v.index], w/total, "REPLACE")
        attr.data[v.index].value = bone_region(obj.vertex_groups[best[0][1]].name)
    print(f"{len(xyz)} bound vertices; {missing} used proximity fallback")


def materials(obj, tmp):
    import numpy as np
    from isolate_tripo_hair import corner_colors, pixels
    mesh = obj.data
    clothes = mesh.materials[0]
    skin, hair = clothes.copy(), clothes.copy()
    mesh.materials.append(skin)
    mesh.materials.append(hair)
    for mat, name, profile in ((clothes, "clothes", "standard"), (skin, "skin", "skin"),
                               (hair, "hair", "hair")):
        mat.name = "mat_hero_" + name
        mat["cwe_shading_model"] = profile
    # Preserve the shared ORM atlas, calibrating its cloth response and the skin multiplier.
    tree = clothes.node_tree
    orm = next(n.image for n in tree.nodes if n.type == "TEX_IMAGE" and "ORM" in n.image.name)
    data = pixels(orm, {})
    data[:, :, 1] = .55 + .34 * data[:, :, 1]
    orm.pixels.foreach_set(data.ravel())
    orm.filepath_raw = str(tmp / "hero-orm.png")
    orm.file_format = "PNG"
    orm.save()
    packed = Path(orm.filepath_raw).read_bytes()
    orm.pack(data=packed, data_len=len(packed))
    skin["cwe_roughness_factor"] = .67
    skin["cwe_metallic_factor"] = 0.
    normal = next(n for n in skin.node_tree.nodes if n.type == "NORMAL_MAP")
    normal.inputs["Strength"].default_value = .42
    hair["cwe_specular_tint"] = (.24, .19, .15)
    counts = np.array([p.loop_total for p in mesh.polygons])
    starts = counts.cumsum()-counts
    loops = np.arange(len(mesh.loops))
    vertices = np.array([l.vertex_index for l in mesh.loops])
    samples = corner_colors(mesh, clothes, loops, vertices, starts, counts, {})
    rgb = np.add.reduceat(samples, starts)/counts[:, None]
    xyz = np.add.reduceat(coordinates(mesh)[vertices], starts)/counts[:, None]
    x, y, z = xyz.T
    r, g, b = rgb.T
    hands = (abs(x) > .35) & (z < .95) & (r > 1.20*g)
    neck = (z > 1.44) & (abs(x) < .083) & (r > 1.22*g)
    # The chin and jaw overhang the collar. Include their underside even
    # where the beard atlas is as dark as the jacket.
    neck |= (z > 1.508) & (abs(x) < .077) & (y < .07)
    # The mid-forehead and brows sit forward of the temple hairline.
    hairline = np.interp(y, [-.11, -.065, -.025, .025], [1.727, 1.707, 1.65, 1.595])
    scalp = z > hairline
    # Brown hair has low luminance next to forehead, temple and ear skin.
    scalp &= (r < .38) & (g < .32)
    slot = np.where(scalp, 2, np.where(hands | neck | (z > 1.547), 1, 0))
    mesh.polygons.foreach_set("material_index", slot.astype(np.int32))
    print("Clothes, skin, hair faces:", np.bincount(slot))


def preserve_skin_normals(obj):
    """Fit continuous skin normals before opening the UV seams for decimation."""
    import numpy as np
    from mathutils.kdtree import KDTree
    mesh = obj.data
    mesh.update()
    xyz = coordinates(mesh)
    source = np.array([v.normal[:] for v in mesh.vertices])
    # Only skin is smoothed. Cloth keeps its scanned folds and seams.
    skin = np.zeros(len(xyz), bool)
    for poly in mesh.polygons:
        if poly.material_index == 1:
            skin[list(poly.vertices)] = True
    tree = KDTree(len(xyz))
    for index, point in enumerate(xyz):
        tree.insert(point, index)
    tree.balance()
    normals = source.copy()
    for index, point in enumerate(xyz):
        if point[2] < 1.43 or not skin[index]:
            continue
        near = tree.find_n(point, 18)
        ids = [i for _, i, _ in near]
        weights = np.exp([-.5*(dist/.013)**2 for _, _, dist in near])
        if point[2] < 1.6:
            # The collar lip sits millimetres from the neck and faces it.
            # Ignore opposing surfaces so the neck normal cannot swing upward.
            weights *= np.clip(source[ids] @ source[index], 0., 1.)**2
        normal = weights @ source[ids]
        magnitude = np.linalg.norm(normal)
        if magnitude > 1e-6:
            normals[index] = normal / magnitude
    attr = mesh.attributes.new("cwe_surface_normal", "FLOAT_VECTOR", "POINT")
    attr.data.foreach_set("vector", normals.astype(np.float32).ravel())


def split_atlas_seams(obj):
    """Stop LOD edge collapses from interpolating across unrelated atlas islands."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    uv = bm.loops.layers.uv.active
    seams = []
    for edge in bm.edges:
        if len(edge.link_loops) != 2:
            continue
        a, b = edge.link_loops
        if (a[uv].uv - b.link_loop_next[uv].uv).length > 1e-5 or (
                a.link_loop_next[uv].uv - b[uv].uv).length > 1e-5:
            seams.append(edge)
    bmesh.ops.split_edges(bm, edges=seams)
    bm.to_mesh(obj.data)
    bm.free()


def stride_offset(source, fitted, probes, phase):
    """Keep the donor's rolling outsole trajectory after changing leg lengths."""
    from mathutils import Vector
    offset = Vector((0., 0., 0.))
    # The clips share right strike at phase zero and left strike at 0.5.
    # Crossfade the two support solutions for a continuous looping pelvis.
    right = max(0., min(1., .5 + 4. * math.sin(math.tau * phase)))
    for side, weight in (("r", right), ("l", 1.-right)):
        positions = [(source[key] @ donor, fitted[key] @ target)
                     for key, donor, target in probes[side]]
        a, b = min(positions, key=lambda pair: pair[0].z)
        offset += (a-b)*weight
    return Vector((0., offset.y, offset.z))


def retarget_actions(rig, source_rest):
    """Transfer the template's absolute local joint rotations onto the fitted bind."""
    import bpy
    from mathutils import Matrix, Quaternion, Vector
    from cook_glb import armature_actions
    rig.data.pose_position = "POSE"
    anim = rig.animation_data_create()
    clips = list(armature_actions(rig))
    anim.use_nla = False
    for track in list(anim.nla_tracks):
        anim.nla_tracks.remove(track)
    source_local = {}
    fitted_local = {}
    probes = {"r": [], "l": []}
    for b in rig.data.bones:
        source_local[b.name] = (source_rest[b.parent.name].inverted() @ source_rest[b.name]
                                if b.parent else source_rest[b.name])
        fitted_local[b.name] = (b.parent.matrix_local.inverted() @ b.matrix_local
                                if b.parent else b.matrix_local)
    for side, x in (("l", .113), ("r", -.113)):
        for part, y in (("foot", .09), ("toe", -.186)):
            key = part + "_" + side
            point = Vector((x, y, 0.))
            probes[side].append((key, source_rest[key].inverted() @ point,
                                 rig.data.bones[key].matrix_local.inverted() @ point))
    for action, slot in clips:
        anim.action = action
        anim.action_slot = slot
        frames = range(math.floor(action.frame_range[0]), math.ceil(action.frame_range[1])+1)
        samples = []
        for f in frames:
            bpy.context.scene.frame_set(f)
            samples.append([pb.matrix_basis.copy() for pb in rig.pose.bones])
        old_name = action.name
        action.name = "donor_" + old_name
        dest = bpy.data.actions.new(old_name)
        dest.use_fake_user = True
        anim.action = dest
        previous = {}
        gait = old_name in {"walk", "jog", "sprint", "crouch_walk"}
        for f, bases in zip(frames, samples):
            source, fitted = {}, {}
            for pb, basis in zip(rig.pose.bones, bases):
                b = pb.bone
                local = fitted_local[b.name]
                corr = local.to_quaternion().inverted() @ source_local[b.name].to_quaternion()
                q = corr @ basis.to_quaternion()
                if pb.name in previous:
                    q.make_compatible(previous[pb.name])
                previous[pb.name] = q.copy()
                pb.rotation_mode = "QUATERNION"
                pb.rotation_quaternion = q
                pb.location = corr @ basis.translation
                pb.keyframe_insert("rotation_quaternion", frame=f, group=pb.name)
                pb.keyframe_insert("location", frame=f, group=pb.name)
                if gait:
                    donor = source_local[b.name] @ basis
                    target = local @ Matrix.LocRotScale(pb.location, q, None)
                    source[b.name] = source[b.parent.name] @ donor if b.parent else donor
                    fitted[b.name] = fitted[b.parent.name] @ target if b.parent else target
            if gait:
                hips = rig.pose.bones["hips"]
                offset = stride_offset(source, fitted, probes, (f-frames[0]) / (len(frames)-1))
                hips.location += fitted_local["hips"].to_3x3().inverted() @ offset
                hips.keyframe_insert("location", frame=f, group=hips.name)
        bpy.data.actions.remove(action)
    anim.action = None
    for pb in rig.pose.bones:
        pb.rotation_quaternion = Quaternion()
        pb.location = (0, 0, 0)
    rig.data.pose_position = "REST"


def main(argv):
    import bpy
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", type=Path, default=ROOT/"out/cooked/hero-street-male.pbrbin")
    args = p.parse_args(argv)
    rig = template(ROOT/"assets/characters/human-mannequin.blend")
    rest = {b.name: b.matrix_local.copy() for b in rig.data.bones}
    meshes = read_meshes(args.input)
    if len(meshes) != 1:
        raise ValueError("Expected one textured street scan")
    obj = meshes[0]
    obj.name = "Street protagonist"
    orient(obj)
    obj["cwe_preserve_height"] = True
    fit_rig(obj, rig)
    weight_scan(obj, rig)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent.resolve()) as work:
        tmp = Path(work)
        materials(obj, tmp)
        preserve_skin_normals(obj)
        split_atlas_seams(obj)
        retarget_actions(rig, rest)
        source = tmp/"hero-rig.blend"
        save_asset(source, [rig, obj])
        cooked = tmp / args.output.name
        subprocess.run(["python3", str(ROOT/"scripts/cook_glb.py"), str(source),
                        "--lods", "42000,16000,6000", "--max-tex", "4096", "--no-ground-align",
                        "-o", str(cooked)], check=True)
        report = cooked.with_suffix(cooked.suffix + ".json")
        metadata = json.loads(report.read_text())
        metadata.update(source=str(args.input.resolve()), output=str(args.output.resolve()),
                        source_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest())
        report.write_text(json.dumps(metadata, indent=2) + "\n")
        cooked.replace(args.output)
        report.replace(args.output.with_suffix(args.output.suffix + ".json"))


if __name__ == "__main__":
    launch(__file__, main)
