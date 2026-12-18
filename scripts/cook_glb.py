#!/usr/bin/env python3
"""Cook a .glb, .gltf, or .blend PBR asset into a self-contained CWEPBR1 binary.

Usage (runs Blender headlessly automatically when invoked via python3):
    python3 scripts/cook_glb.py input.glb [--output out.pbrbin] [options]
    ./cook-asset input.glb [--output out.pbrbin] [options]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

MAGIC = b"CWEPBR1\x00"
VERSION = 1
FLAG_ORGANIC_DETAIL = 1 << 0
FLAG_WIND_SWAY = 1 << 1
FLAG_SKINNED = 1 << 2
FLAG_MORPH_TARGETS = 1 << 3
FLAG_BODY_REGION_MASK = 1 << 4
FLAG_MATERIAL_PROFILES = 1 << 5
SHADING_MODELS = ("standard", "skin", "eye", "hair")
REGIONS = ("head", "neck", "torso", "upper_arms", "forearms", "hands",
           "pelvis", "thighs", "shins", "feet")
REGION_GROUPS = {"body_" + name: i for i, name in enumerate(REGIONS)}
VERSION_SKINNED = 2
MAX_SKIN_BONES = 96


def in_blender() -> bool:
    try:
        import bpy  # noqa: F401
        return True
    except ImportError:
        return False


def relaunch_in_blender() -> int:
    blender = shutil.which("blender")
    if not blender:
        sys.stderr.write("cook_glb: blender executable not found on PATH\n")
        return 1
    cmd = [
        blender,
        "-b",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "-P",
        str(Path(__file__).resolve()),
        "--",
        *sys.argv[1:],
    ]
    return subprocess.run(cmd, check=False).returncode


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cook glTF/GLB/Blend asset into CWEPBR1 binary.")
    p.add_argument("input", help="Source .glb, .gltf, or .blend file")
    p.add_argument("-o", "--output", help="Output .pbrbin path (default: next to input)")
    p.add_argument("--scale", type=float, default=1.0, help="Uniform scale multiplier")
    p.add_argument("--target-height", type=float, default=0.0,
                   help="Normalize total Y-height to this many metres (overrides --scale)")
    p.add_argument("--target-length", type=float, default=0.0,
                   help="Normalize max horizontal extent (X/Z) to this many metres (overrides --scale)")
    p.add_argument("--yaw", type=float, default=0.0,
                   help="Rotate around engine +Y axis in degrees")
    p.add_argument("--no-ground-align", action="store_true",
                   help="Keep original origin instead of grounding minY=0 and centering XZ")
    p.add_argument("--max-tex", type=int, default=2048,
                   help="Maximum texture width/height in pixels (default: 2048)")
    p.add_argument("--lods", default="0,24000,5000",
                   help="Comma-separated triangle budgets for Close,Mid,Far LODs (0 keeps native mesh; default 0,24000,5000)")
    p.add_argument("--no-skinning", action="store_true", help="Bake current mesh pose as a v1 prop")
    p.add_argument("--merge-parts", action="store_true",
                   help="Force all meshes into a single root part")
    p.add_argument("--match-lod-bounds", action="store_true",
                   help="Match decimated LOD bounds to the close mesh (single-mesh props only)")
    p.add_argument("--keep-all-parts", action="store_true",
                   help="Keep every mesh object as an individual part")
    p.add_argument("--organic-detail", action="store_true",
                   help="Enable world-space triplanar scanned bark/wood/moss/leaf detail + translucency in engine")
    p.add_argument("--wind-sway", action="store_true",
                   help="Enable live planetary wind sway + canopy flutter in engine")
    p.add_argument("--preset", choices=("none", "tree"), default="none",
                   help="Asset shading preset ('tree' enables --organic-detail and --wind-sway)")
    p.add_argument("--shading-model", choices=("auto", *SHADING_MODELS), default="auto")
    p.add_argument("--tag-body-regions", action="store_true",
                   help="Fill missing anatomical groups from bone weights")
    return p.parse_args(argv)


def material_profile(material, override):
    model = override
    if model == "auto" and material:
        model = str(material.get("cwe_shading_model", "auto")).lower()
    if model == "auto":
        # Blender/glTF names include concatenations such as "scalphair".
        # Exclude unrelated prop terms containing the same letters.
        name = re.sub(r"([a-z])([A-Z])", r"\1_\2", material.name if material else "").lower()
        words = [word for word in re.findall("[a-z]+", name)
                 if not word.endswith(("chair", "surface", "interface", "crosshair"))]
        model = "standard"
        for candidate, stems in (("hair", ("hair", "beard", "mustache", "moustache", "brow", "lash", "eyebrow", "eyelash")),
                                 ("eye", ("eye", "cornea", "iris")),
                                 ("skin", ("skin", "face", "flesh"))):
            if any(stem in word for word in words for stem in stems):
                model = candidate
                break
    return SHADING_MODELS.index(model)


def bone_region(name):
    name = re.sub("[^a-z]", "", name.lower())
    for region, stems in (("forearms", ("forearm", "lowerarm")),
                          ("upper_arms", ("upperarm", "shoulder", "clavicle", "arm")),
                          ("hands", ("hand", "finger", "thumb")),
                          ("feet", ("foot", "toe", "ankle")),
                          ("thighs", ("thigh", "upleg", "upperleg")),
                          ("shins", ("shin", "calf", "lowerleg", "leg")),
                          ("pelvis", ("hips", "pelvis")),
                          ("torso", ("spine", "chest", "torso")),
                          ("neck", ("neck",)), ("head", ("head", "jaw", "eye"))):
        if any(stem in name for stem in stems):
            return REGIONS.index(region)
    return 15


def point_regions(obj, depsgraph):
    """glTF retains point attributes but strips non-joint vertex groups."""
    from mathutils.kdtree import KDTree
    ev = obj.evaluated_get(depsgraph)
    mesh = ev.to_mesh()
    try:
        attr = next((a for a in mesh.attributes if a.name.upper() == "_BODY_REGION"), None)
        if attr is None:
            return None
        if attr.domain != "POINT" or attr.data_type not in ("FLOAT", "INT", "INT8"):
            raise ValueError(f"{obj.name}: _BODY_REGION must be a scalar POINT attribute")
        raw = [v.value for v in attr.data]
        values = [round(x) for x in raw]
        if any(abs(x-i) > 1e-4 for x,i in zip(raw, values)):
            raise ValueError(f"{obj.name}: fractional _BODY_REGION")
        # Powers of two are ambiguous; glTF defaults to authored bit masks.
        # A direct-index author can explicitly disambiguate a head-only mesh.
        encoding = obj.get("cwe_body_region_encoding")
        if encoding is None:
            encoding = "index" if any(i > 0 and i & (i-1) for i in values) else "bit"
        if encoding == "bit" and all(i == 0 or (0 < i <= 512 and not i & (i-1)) for i in values):
            regions = [i.bit_length()-1 if i else 15 for i in values]
        elif encoding == "index" and all(0 <= i <= 15 for i in values):
            regions = values
        else:
            raise ValueError(f"{obj.name}: invalid _BODY_REGION {encoding} values")
        tree = KDTree(len(regions))
        for v in mesh.vertices:
            tree.insert(v.co, v.index)
        tree.balance()
        return regions, tree
    finally:
        ev.to_mesh_clear()


def evaluated_morphs(obj, depsgraph, transform):
    """Sample keyed geometry through the same rest-pose modifier stack as the base."""
    from mathutils.kdtree import KDTree
    keys = obj.data.shape_keys
    if not keys or len(keys.key_blocks) < 2:
        return None
    basis = keys.reference_key
    vertex_matrix = transform.to_3x3()
    normal_matrix = vertex_matrix.inverted_safe().transposed()

    def sample():
        ev = obj.evaluated_get(depsgraph)
        mesh = ev.to_mesh()
        try:
            return ([v.co.copy() for v in mesh.vertices],
                    [(normal_matrix @ lp.normal).normalized() for lp in mesh.loops],
                    [lp.vertex_index for lp in mesh.loops])
        finally:
            ev.to_mesh_clear()

    positions, normals, indices = sample()
    tree = KDTree(len(positions))
    representative = [0] * len(positions)
    for i, pos in enumerate(positions):
        tree.insert(pos, i)
    tree.balance()
    for i, vi in enumerate(indices):
        representative[vi] = i
    targets = {}
    for key in keys.key_blocks:
        if key == basis:
            continue
        key.value = 1
        depsgraph.update()
        pos, norm, topology = sample()
        key.value = 0
        depsgraph.update()
        if len(pos) != len(positions) or topology != indices:
            raise ValueError(f"{obj.name}: {key.name} changes evaluated topology")
        moved = {}
        for i, (a, b) in enumerate(zip(positions, pos)):
            delta = vertex_matrix @ (b - a)
            if delta.length_squared > 1e-10:
                moved[i] = delta
        targets[key.name] = (moved, {i: norm[i] - normals[i] for i, vi in enumerate(indices) if vi in moved})
    return tree, representative, targets


def pack_name(name):
    raw = name.encode("utf-8")
    return struct.pack("<I", len(raw)) + raw


def local_trs(model, parent):
    local = parent.inverted() @ model if parent is not None else model
    pos, rot, scale = local.decompose()
    return (*pos, rot.x, rot.y, rot.z, rot.w, *scale)


def armature_actions(rig):
    """Prefer the rig's glTF/NLA slot binding, including multi-object actions."""
    import bpy
    bindings = {}
    anim = rig.animation_data_create()
    for track in anim.nla_tracks:
        for strip in track.strips:
            if strip.action:
                bindings[strip.action] = getattr(strip, "action_slot", None)
    if anim.action:
        bindings[anim.action] = getattr(anim, "action_slot", None)
    bone_paths = tuple(pb.path_from_id() + "." for pb in rig.pose.bones)
    for action in sorted(bpy.data.actions, key=lambda a: a.name):
        if action in bindings:
            yield action, bindings[action]
        elif hasattr(action, "slots"):
            for slot in action.slots:
                curves = (curve for layer in action.layers for strip in layer.strips
                          for bag in strip.channelbags if bag.slot_handle == slot.handle
                          for curve in bag.fcurves)
                if any(c.data_path.startswith(bone_paths) for c in curves):
                    yield action, slot
                    break
        elif any(c.data_path.startswith(bone_paths) for c in action.fcurves):
            yield action, None


def pack_skeleton(rig, bones, bone_indices, world):
    import bpy
    from mathutils import Matrix, Quaternion

    # Vertex positions and inverse binds share the *same* asset/model space.
    scene = bpy.context.scene
    model = [world @ rig.matrix_world @ b.matrix_local for b in bones]
    parents = [bone_indices[b.parent.name] if b.parent else -1 for b in bones]
    head_tags = ("head", "neck", "jaw", "eye", "hair", "face", "ear", "hat", "helmet")
    buf = bytearray()
    rebuilt = []
    for i, bone in enumerate(bones):
        parent = parents[i]
        trs = local_trs(model[i], model[parent] if parent >= 0 else None)
        inv = model[i].inverted()
        rest = Matrix.LocRotScale(trs[:3], Quaternion((trs[6], *trs[3:6])), trs[7:])
        rebuilt.append(rebuilt[parent] @ rest if parent >= 0 else rest)
        check = rebuilt[i] @ inv
        if max(abs(check[r][c] - int(r == c)) for r in range(4) for c in range(4)) > 0.0002:
            raise ValueError(f"Rest transform of {bone.name} cannot be represented by local TRS")
        # "forearm" contains "ear"; its geometry must remain visible in first person.
        tag_name = bone.name.lower().replace("forearm", "")
        masked = any(tag in tag_name for tag in head_tags)
        buf.extend(pack_name(bone.name))
        buf.extend(struct.pack("<iI16f10f", parent, int(masked),
                               *(inv[r][c] for c in range(4) for r in range(4)), *trs))

    actions = list(armature_actions(rig))
    rig.data.pose_position = "POSE"
    anim = rig.animation_data_create()
    anim.use_nla = False
    rig_basis = rig.matrix_basis.copy()
    fps = scene.render.fps / scene.render.fps_base
    rate = 30
    for action, slot in actions:
        anim.action = None
        rig.matrix_basis = rig_basis
        for pb in rig.pose.bones:
            pb.matrix_basis = Matrix.Identity(4)
        anim.action = action
        if slot is not None:
            anim.action_slot = slot
        start, end = action.frame_range
        duration = (end - start) / fps
        frame_count = math.ceil(duration * rate - 1e-7) + 1
        buf.extend(pack_name(action.name))
        buf.extend(struct.pack("<2fI", duration, rate, frame_count))
        for frame in range(frame_count):
            f = min(start + frame * fps / rate, end)
            scene.frame_set(math.floor(f), subframe=f - math.floor(f))
            eval_rig = rig.evaluated_get(bpy.context.evaluated_depsgraph_get())
            root = world @ eval_rig.matrix_world
            model = [root @ eval_rig.pose.bones[b.name].matrix for b in bones]
            for i, parent in enumerate(parents):
                buf.extend(struct.pack("<10f", *local_trs(model[i], model[parent] if parent >= 0 else None)))
    return buf, [a.name for a, _ in actions]


def seat_feet(mesh, stations):
    """Seat paired feet along Blender +Y on one floor, tapering at the ankles."""
    import numpy as np

    mesh.calc_loop_triangles()
    points = np.array([v.co[:] for v in mesh.vertices])
    used = np.zeros(len(points), dtype=bool)
    used[[i for tri in mesh.loop_triangles for i in tri.vertices]] = True
    height = points[:, 2]
    floor = height[used].min()
    ankle = floor + .20 * np.ptp(height[used])
    station = abs(points[:, 1, None] - np.asarray(stations)).argmin(axis=1)
    for i in range(len(stations)):
        for left in (True, False):
            limb = used & (station == i) & ((points[:, 0] < 0) == left) & (height < ankle)
            if not limb.any():
                raise ValueError("Missing foot at authored ground contact")
            sole = height[limb].min()
            t = (height[limb]-sole) / (ankle-sole)
            height[limb] -= (sole-floor) * (1 - t*t*(3-2*t))
    mesh.vertices.foreach_set("co", points.astype(np.float32).ravel())
    mesh.update()


def run_cook(args: argparse.Namespace) -> None:
    import bpy
    import numpy as np
    from mathutils import Euler, Matrix, Vector

    src_path = Path(args.input).resolve()
    if not src_path.exists():
        raise FileNotFoundError(f"Input asset not found: {src_path}")

    out_path = Path(args.output).resolve() if args.output else src_path.with_suffix(".pbrbin")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lod_budgets = [max(0, int(x.strip())) for x in args.lods.split(",") if x.strip()]
    if not lod_budgets:
        lod_budgets = [0, 24000, 5000]
    lod_budgets = lod_budgets[:3]

    # Load source scene cleanly.
    ext = src_path.suffix.lower()
    if ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(src_path))
    elif ext in (".glb", ".gltf"):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(src_path), disable_bone_shape=True)
    else:
        raise ValueError(f"Unsupported input format '{ext}'; expected .glb, .gltf, or .blend")

    bpy.context.view_layer.update()

    # Collect visible renderable mesh objects.
    mesh_objs = [
        o for o in bpy.data.objects
        if o.type == "MESH" and not o.hide_render and not o.hide_viewport and len(o.data.polygons) > 0
    ]
    if not mesh_objs:
        raise RuntimeError(f"No renderable mesh objects found in {src_path}")

    if args.match_lod_bounds and len(mesh_objs) != 1:
        raise ValueError("--match-lod-bounds requires a single mesh")
    rig = None
    bones, bone_indices = [], {}
    if not args.no_skinning:
        rigs = {o.find_armature() for o in mesh_objs} - {None}
        if not rigs:
            rigs = {o for o in bpy.context.scene.objects if o.type == "ARMATURE"}
        if len(rigs) > 1:
            raise ValueError("CWEPBR1 supports one armature per package")
        if rigs:
            rig = rigs.pop()
            bones = sorted(rig.data.bones, key=lambda b: (len(b.parent_recursive), b.name))
            if not 1 <= len(bones) <= MAX_SKIN_BONES:
                raise ValueError(f"Skeleton must have 1..{MAX_SKIN_BONES} bones, got {len(bones)}")
            bone_indices = {b.name: i for i, b in enumerate(bones)}
            rig.data.pose_position = "REST"
            bpy.context.view_layer.update()

    # Geometry is serialized in the Basis pose regardless of the saved sliders.
    for obj in mesh_objs:
        keys = obj.data.shape_keys
        if keys:
            # Export the authored shapes independently of animated sliders or
            # an absolute-key evaluation time saved in the source scene.
            keys.animation_data_clear()
            if not keys.use_relative:
                keys.use_relative = True
                for key in keys.key_blocks:
                    key.relative_key = keys.reference_key
            obj.show_only_shape_key = False
            for key in keys.key_blocks:
                key.value = 0
                key.mute = False
    bpy.context.view_layer.update()

    # Convert Blender Z-up -> Engine Y-up right-handed: (x, y, z)_B -> (x, z, -y)_E.
    # This is the exact inverse of Blender's glTF import rotation (+90 deg around X).
    B_TO_E = Matrix((
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, -1.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ))
    yaw_rad = math.radians(args.yaw)
    YAW_E = Matrix.Rotation(yaw_rad, 4, "Y")
    BASE_XFORM = YAW_E @ B_TO_E

    # Compute raw engine-space bounding box to determine scale & ground alignment.
    all_pts = []
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for o in mesh_objs:
        mw = BASE_XFORM @ o.matrix_world
        for corner in o.bound_box:
            all_pts.append(mw @ Vector(corner))
    raw_lo = Vector((min(p.x for p in all_pts), min(p.y for p in all_pts), min(p.z for p in all_pts)))
    raw_hi = Vector((max(p.x for p in all_pts), max(p.y for p in all_pts), max(p.z for p in all_pts)))
    raw_size = raw_hi - raw_lo

    scale = args.scale
    if args.target_height > 0.0 and raw_size.y > 1e-6:
        scale = args.target_height / raw_size.y
    elif args.target_length > 0.0 and max(raw_size.x, raw_size.z) > 1e-6:
        scale = args.target_length / max(raw_size.x, raw_size.z)

    scale_m = Matrix.Scale(scale, 4)
    if args.no_ground_align:
        offset = Vector((0.0, 0.0, 0.0))
    else:
        cx = 0.5 * (raw_lo.x + raw_hi.x) * scale
        cy = raw_lo.y * scale
        cz = 0.5 * (raw_lo.z + raw_hi.z) * scale
        offset = Vector((-cx, -cy, -cz))

    WORLD_XFORM = Matrix.Translation(offset) @ scale_m @ BASE_XFORM

    # Determine articulated Part hierarchy.
    # Rule:
    #   1) --merge-parts -> 1 root part.
    #   2) --keep-all-parts -> 1 part per mesh object.
    #   3) Auto: if EMPTY parent nodes own meshes (e.g. rigged vehicle like survey-bike),
    #      each EMPTY that owns meshes (or sits in their ancestor chain) becomes a named Part
    #      preserving parent-child pivots. Otherwise if <= 32 meshes (e.g. Tripo segmented GLB),
    #      each mesh object is its own Part; else merge to 1 root Part.
    empty_owners: set[bpy.types.Object] = set()
    for o in mesh_objs:
        cur = o.parent
        while cur is not None:
            if cur.type == "EMPTY":
                empty_owners.add(cur)
            cur = cur.parent

    parts_spec: list[dict] = []  # {name, parent_idx, pivot (Engine Vector), objects: [bpy.Object]}

    if rig or args.merge_parts:
        parts_spec.append({"name": src_path.stem, "parent_idx": -1, "pivot": Vector((0, 0, 0)), "objects": mesh_objs})
    elif args.keep_all_parts or (not empty_owners and len(mesh_objs) <= 32):
        # Preserve each mesh object as an independent named part.
        obj_to_idx: dict[bpy.types.Object, int] = {}
        ordered = sorted(mesh_objs, key=lambda o: o.name)
        for o in ordered:
            # Pivot at object origin if inside bounds, else bounding-box center.
            mw = WORLD_XFORM @ o.matrix_world
            corners = [mw @ Vector(c) for c in o.bound_box]
            lo = Vector((min(p.x for p in corners), min(p.y for p in corners), min(p.z for p in corners)))
            hi = Vector((max(p.x for p in corners), max(p.y for p in corners), max(p.z for p in corners)))
            orig = mw.translation.copy()
            pad = (hi - lo) * 0.25 + Vector((0.05, 0.05, 0.05))
            if (lo.x - pad.x <= orig.x <= hi.x + pad.x and
                lo.y - pad.y <= orig.y <= hi.y + pad.y and
                lo.z - pad.z <= orig.z <= hi.z + pad.z):
                pivot = orig
            else:
                pivot = (lo + hi) * 0.5
            obj_to_idx[o] = len(parts_spec)
            parts_spec.append({"name": o.name, "parent_idx": -1, "pivot": pivot, "objects": [o]})
        for o, idx in obj_to_idx.items():
            if o.parent in obj_to_idx:
                parts_spec[idx]["parent_idx"] = obj_to_idx[o.parent]
    elif empty_owners:
        # Topological order of empties from roots down.
        def depth(obj):
            d, cur = 0, obj.parent
            while cur is not None:
                d += 1
                cur = cur.parent
            return d

        ordered_empties = sorted(empty_owners, key=lambda o: (depth(o), o.name))
        empty_to_idx: dict[bpy.types.Object, int] = {}
        for e in ordered_empties:
            pidx = -1
            cur = e.parent
            while cur is not None:
                if cur in empty_to_idx:
                    pidx = empty_to_idx[cur]
                    break
                cur = cur.parent
            pivot = (WORLD_XFORM @ e.matrix_world).translation.copy()
            empty_to_idx[e] = len(parts_spec)
            parts_spec.append({"name": e.name, "parent_idx": pidx, "pivot": pivot, "objects": []})

        orphan_meshes = []
        for o in mesh_objs:
            cur = o.parent
            assigned = False
            while cur is not None:
                if cur in empty_to_idx:
                    parts_spec[empty_to_idx[cur]]["objects"].append(o)
                    assigned = True
                    break
                cur = cur.parent
            if not assigned:
                orphan_meshes.append(o)
        if orphan_meshes:
            parts_spec.append({
                "name": src_path.stem,
                "parent_idx": -1,
                "pivot": Vector((0, 0, 0)),
                "objects": orphan_meshes,
            })
    else:
        parts_spec.append({"name": src_path.stem, "parent_idx": -1, "pivot": Vector((0, 0, 0)), "objects": mesh_objs})

    # --- Material & Texture Extraction ---
    tex_blobs: list[dict] = []  # {width, height, channels, is_srgb, png_bytes}
    tex_cache: dict[tuple, int] = {}

    def image_to_rgba_np(img: bpy.types.Image, max_dim: int) -> tuple[np.ndarray, int, int]:
        w, h = img.size[0], img.size[1]
        if w <= 0 or h <= 0:
            return np.full((1, 1, 4), 1.0, dtype=np.float32), 1, 1
        # Work on a copy if we need to resize so we never mutate source scene data.
        work = img
        temp_copy = None
        if max(w, h) > max_dim:
            scale_f = max_dim / float(max(w, h))
            nw = max(1, int(round(w * scale_f)))
            nh = max(1, int(round(h * scale_f)))
            temp_copy = img.copy()
            temp_copy.scale(nw, nh)
            work = temp_copy
            w, h = nw, nh
        pixels = np.empty(w * h * 4, dtype=np.float32)
        work.pixels.foreach_get(pixels)
        if temp_copy is not None:
            bpy.data.images.remove(temp_copy)
        arr = pixels.reshape((h, w, 4))
        # Flip vertically: Blender image pixels are bottom-up; glTF/OpenGL UV0 with v-flip expects top-down PNG.
        arr = arr[::-1, :, :]
        return arr, w, h

    def encode_png(arr_u8: np.ndarray, is_srgb: bool) -> bytes:
        del is_srgb
        h, w, ch = arr_u8.shape
        if ch not in (3, 4):
            raise ValueError(f"Unsupported PNG channel count: {ch}")
        color_type = 6 if ch == 4 else 2  # RGBA or RGB

        def chunk(tag: bytes, payload: bytes) -> bytes:
            crc = zlib.crc32(tag)
            crc = zlib.crc32(payload, crc) & 0xFFFFFFFF
            return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

        ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
        # Prepend PNG filter byte 0 (None) to each scanline using vectorized NumPy.
        rows = arr_u8.reshape((h, w * ch))
        raw = np.empty((h, w * ch + 1), dtype=np.uint8)
        raw[:, 0] = 0
        raw[:, 1:] = rows
        idat = zlib.compress(raw.tobytes(), level=6)
        return (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", idat)
            + chunk(b"IEND", b"")
        )

    def register_single_image(img: bpy.types.Image | None, is_srgb: bool, channels: int) -> int:
        if img is None or img.size[0] <= 0 or img.size[1] <= 0:
            return -1
        key = ("img", img.as_pointer(), is_srgb, channels, args.max_tex)
        if key in tex_cache:
            return tex_cache[key]
        arr, w, h = image_to_rgba_np(img, args.max_tex)
        u8 = np.clip(np.rint(arr[:, :, :channels] * 255.0), 0, 255).astype(np.uint8)
        png = encode_png(u8, is_srgb=is_srgb)
        idx = len(tex_blobs)
        tex_blobs.append({"width": w, "height": h, "channels": channels, "is_srgb": is_srgb, "png": png})
        tex_cache[key] = idx
        return idx

    def register_orm_image(
        ao_src: tuple[bpy.types.Image, int] | None,
        rough_src: tuple[bpy.types.Image, int] | None,
        metal_src: tuple[bpy.types.Image, int] | None,
    ) -> int:
        if ao_src is None and rough_src is None and metal_src is None:
            return -1
        key = (
            "orm",
            (ao_src[0].as_pointer(), ao_src[1]) if ao_src else None,
            (rough_src[0].as_pointer(), rough_src[1]) if rough_src else None,
            (metal_src[0].as_pointer(), metal_src[1]) if metal_src else None,
            args.max_tex,
        )
        if key in tex_cache:
            return tex_cache[key]

        # Determine target resolution from the largest participating map (clamped to max_tex).
        imgs = [s[0] for s in (ao_src, rough_src, metal_src) if s is not None and s[0].size[0] > 0]
        if not imgs:
            return -1
        # Fast path: all present sources point to the same already-packed glTF ORM image.
        unique_ptrs = {im.as_pointer() for im in imgs}
        if len(unique_ptrs) == 1:
            im = imgs[0]
            arr, w, h = image_to_rgba_np(im, args.max_tex)
            out = np.empty((h, w, 3), dtype=np.float32)
            out[:, :, 0] = arr[:, :, ao_src[1]] if ao_src else 1.0
            out[:, :, 1] = arr[:, :, rough_src[1]] if rough_src else 1.0
            out[:, :, 2] = arr[:, :, metal_src[1]] if metal_src else 1.0
        else:
            ref = max(imgs, key=lambda im: im.size[0] * im.size[1])
            ref_arr, w, h = image_to_rgba_np(ref, args.max_tex)
            del ref_arr

            def sample_channel(src: tuple[bpy.types.Image, int] | None, default_val: float) -> np.ndarray:
                if src is None:
                    return np.full((h, w), default_val, dtype=np.float32)
                im, ch = src
                if im.size[0] == w and im.size[1] == h:
                    a, _, _ = image_to_rgba_np(im, args.max_tex)
                    return a[:, :, ch]
                cp = im.copy()
                cp.scale(w, h)
                a, _, _ = image_to_rgba_np(cp, max(w, h))
                bpy.data.images.remove(cp)
                return a[:, :, ch]

            out = np.empty((h, w, 3), dtype=np.float32)
            out[:, :, 0] = sample_channel(ao_src, 1.0)
            out[:, :, 1] = sample_channel(rough_src, 1.0)
            out[:, :, 2] = sample_channel(metal_src, 1.0)

        u8 = np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)
        png = encode_png(u8, is_srgb=False)
        idx = len(tex_blobs)
        tex_blobs.append({"width": w, "height": h, "channels": 3, "is_srgb": False, "png": png})
        tex_cache[key] = idx
        return idx

    def trace_image_and_channel(socket, default_channel: int = 0) -> tuple[bpy.types.Image, int] | None:
        if socket is None or not socket.is_linked:
            return None
        visited = set()
        stack = [(socket.links[0], default_channel)]
        while stack:
            link, ch = stack.pop()
            node = link.from_node
            if node in visited:
                continue
            visited.add(node)
            if node.type == "TEX_IMAGE" and node.image is not None:
                if link.from_socket.name == "Alpha":
                    return (node.image, 3)
                return (node.image, ch)
            if node.type in ("SEPARATE_COLOR", "SEPRGB"):
                out_name = link.from_socket.name
                ch_map = {"Red": 0, "R": 0, "Green": 1, "G": 1, "Blue": 2, "B": 2}
                next_ch = ch_map.get(out_name, ch)
                for inp in node.inputs:
                    if inp.is_linked:
                        stack.append((inp.links[0], next_ch))
            elif node.type == "NORMAL_MAP":
                color_inp = node.inputs.get("Color")
                if color_inp and color_inp.is_linked:
                    stack.append((color_inp.links[0], 0))
            elif node.type in ("MIX", "MIX_RGB", "MATH", "MAP_RANGE", "GAMMA", "BRIGHTCONTRAST"):
                for inp in node.inputs:
                    if inp.is_linked:
                        stack.append((inp.links[0], ch))
        return None

    def find_ao_texture(mat: bpy.types.Material) -> tuple[bpy.types.Image, int] | None:
        if not mat.node_tree:
            return None
        for node in mat.node_tree.nodes:
            if node.type == "GROUP" and node.node_tree and "glTF" in node.node_tree.name:
                occ = node.inputs.get("Occlusion")
                if occ and occ.is_linked:
                    return trace_image_and_channel(occ, 0)
        return None

    mat_list: list[dict] = []
    mat_map: dict[int, int] = {}

    def extract_material(bmat: bpy.types.Material | None) -> int:
        key = bmat.as_pointer() if bmat is not None else 0
        if key in mat_map:
            return mat_map[key]

        rec = {
            "profile": material_profile(bmat, args.shading_model),
            "name": bmat.name if bmat else "Default",
            "baseColor": [0.8, 0.8, 0.8, 1.0],
            "metallic": 0.0,
            "roughness": 0.65,
            "emissive": [0.0, 0.0, 0.0],
            "normalScale": 1.0,
            "occlusionStrength": 1.0,
            "alphaCutoff": 0.5,
            "alphaMode": 0,  # 0=OPAQUE, 1=MASK, 2=BLEND
            "doubleSided": 0,
            "albedoTex": -1,
            "normalTex": -1,
            "ormTex": -1,
            "emissiveTex": -1,
        }
        if bmat is not None:
            rec["doubleSided"] = 0 if bmat.use_backface_culling else 1
            if hasattr(bmat, "blend_method"):
                if bmat.blend_method == "CLIP":
                    rec["alphaMode"] = 1
                    rec["alphaCutoff"] = float(getattr(bmat, "alpha_threshold", 0.5))
                elif bmat.blend_method == "BLEND":
                    rec["alphaMode"] = 2
            if bmat.node_tree:
                bsdf = next((n for n in bmat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
                if bsdf:
                    bc_sock = bsdf.inputs.get("Base Color")
                    if bc_sock:
                        if bc_sock.is_linked:
                            src = trace_image_and_channel(bc_sock, 0)
                            if src:
                                rec["albedoTex"] = register_single_image(src[0], is_srgb=True, channels=4)
                                rec["baseColor"] = [1.0, 1.0, 1.0, 1.0]
                                # Check if Multiply mix scales Base Color with a factor.
                                ln = bc_sock.links[0].from_node
                                if ln.type == "MIX" and ln.blend_type == "MULTIPLY":
                                    for inp in ln.inputs:
                                        if inp.type == "RGBA" and not inp.is_linked:
                                            c = inp.default_value
                                            rec["baseColor"] = [float(c[0]), float(c[1]), float(c[2]), float(c[3])]
                            else:
                                c = bc_sock.default_value
                                rec["baseColor"] = [float(c[0]), float(c[1]), float(c[2]), float(c[3])]
                        else:
                            c = bc_sock.default_value
                            rec["baseColor"] = [float(c[0]), float(c[1]), float(c[2]), float(c[3])]

                    alpha_sock = bsdf.inputs.get("Alpha")
                    if rec["profile"] == 3 and alpha_sock and alpha_sock.is_linked and rec["alphaMode"] == 0:
                        rec["alphaMode"] = 1
                    if alpha_sock and not alpha_sock.is_linked:
                        a = float(alpha_sock.default_value)
                        rec["baseColor"][3] = a
                        if a < 0.99 and rec["alphaMode"] == 0:
                            rec["alphaMode"] = 2

                    # Transmission (e.g. glass lenses in survey-bike) -> treat as translucent tint.
                    trans_sock = bsdf.inputs.get("Transmission Weight") or bsdf.inputs.get("Transmission")
                    if trans_sock and not trans_sock.is_linked and float(trans_sock.default_value) > 0.25:
                        if rec["alphaMode"] == 0:
                            rec["alphaMode"] = 2
                        rec["baseColor"][3] = min(rec["baseColor"][3], max(0.22, 1.0 - 0.65 * float(trans_sock.default_value)))

                    m_sock = bsdf.inputs.get("Metallic")
                    r_sock = bsdf.inputs.get("Roughness")
                    m_src = trace_image_and_channel(m_sock, 2) if m_sock and m_sock.is_linked else None
                    r_src = trace_image_and_channel(r_sock, 1) if r_sock and r_sock.is_linked else None
                    ao_src = find_ao_texture(bmat)

                    rec["metallic"] = 1.0 if m_src else float(m_sock.default_value if m_sock else 0.0)
                    rec["roughness"] = 1.0 if r_src else float(r_sock.default_value if r_sock else 0.65)
                    rec["metallic"] *= float(bmat.get("cwe_metallic_factor", 1.0))
                    rec["roughness"] *= float(bmat.get("cwe_roughness_factor", 1.0))
                    rec["ormTex"] = register_orm_image(ao_src, r_src, m_src)

                    n_sock = bsdf.inputs.get("Normal")
                    if n_sock and n_sock.is_linked:
                        n_node = n_sock.links[0].from_node
                        if n_node.type == "NORMAL_MAP":
                            st = n_node.inputs.get("Strength")
                            if st and not st.is_linked:
                                rec["normalScale"] = float(st.default_value)
                        n_src = trace_image_and_channel(n_sock, 0)
                        if n_src:
                            rec["normalTex"] = register_single_image(n_src[0], is_srgb=False, channels=3)

                    e_sock = bsdf.inputs.get("Emission Color") or bsdf.inputs.get("Emission")
                    es_sock = bsdf.inputs.get("Emission Strength")
                    e_strength = float(es_sock.default_value) if (es_sock and not es_sock.is_linked) else 1.0
                    if e_sock and e_sock.is_linked:
                        e_src = trace_image_and_channel(e_sock, 0)
                        if e_src:
                            rec["emissiveTex"] = register_single_image(e_src[0], is_srgb=True, channels=3)
                            rec["emissive"] = [e_strength, e_strength, e_strength]
                    elif e_sock:
                        ec = e_sock.default_value
                        rec["emissive"] = [
                            float(ec[0]) * e_strength,
                            float(ec[1]) * e_strength,
                            float(ec[2]) * e_strength,
                        ]
            else:
                dc = bmat.diffuse_color
                rec["baseColor"] = [float(dc[0]), float(dc[1]), float(dc[2]), float(dc[3])]
                rec["metallic"] = float(bmat.metallic)
                rec["roughness"] = float(bmat.roughness)

        rec["profile_colors"] = [
            tuple(bmat[prop]) if bmat and prop in bmat else None
            for prop in ("cwe_subsurface_color", "cwe_specular_tint")
        ]
        idx = len(mat_list)
        mat_list.append(rec)
        mat_map[key] = idx
        return idx

    # Pre-register materials used by any mesh so material indices are deterministic.
    for part in parts_spec:
        for o in part["objects"]:
            if o.data.materials:
                for m in o.data.materials:
                    extract_material(m)
            else:
                extract_material(None)

    # Measure total triangle count across all parts for proportional LOD decimation.
    total_raw_tris = 0
    for part in parts_spec:
        for o in part["objects"]:
            ev = o.evaluated_get(depsgraph)
            me = ev.to_mesh()
            me.calc_loop_triangles()
            total_raw_tris += len(me.loop_triangles)
            ev.to_mesh_clear()

    # Build vertices, indices, and submeshes for each LOD.
    morph_sources = {o: evaluated_morphs(o, depsgraph, WORLD_XFORM @ o.matrix_world) for o in mesh_objs}
    morph_streams = {name: bytearray() for source in morph_sources.values() if source for name in source[2]}
    point_tags = {o: point_regions(o, depsgraph) for o in mesh_objs}
    tag_regions = any(point_tags.values()) or args.tag_body_regions or any(g.name in REGION_GROUPS for o in mesh_objs for g in o.vertex_groups)
    region_stream = bytearray()
    all_vertices = bytearray()
    skin_vertices = bytearray()
    all_indices: list[int] = []
    submeshes: list[tuple[int, int, int, int, int]] = []  # (lod, partIdx, matIdx, firstIdx, idxCount)
    lod_ranges: list[tuple[int, int]] = []  # (firstSubmesh, submeshCount)
    lod_tri_counts: list[int] = []
    vertex_count = 0

    part_bounds_lo = [Vector((1e9, 1e9, 1e9)) for _ in parts_spec]
    part_bounds_hi = [Vector((-1e9, -1e9, -1e9)) for _ in parts_spec]
    asset_lo = Vector((1e9, 1e9, 1e9))
    asset_hi = Vector((-1e9, -1e9, -1e9))

    def pack_mesh_eval(
        obj: bpy.types.Object,
        eval_mesh: bpy.types.Mesh,
        xform: Matrix,
        pivot: Vector,
        obj_materials: list[int],
        part_idx: int,
        lod_idx: int,
        mat_buckets: dict[int, list[int]],
        decimated: bool = False,
    ) -> None:
        nonlocal vertex_count
        eval_mesh.calc_loop_triangles()
        if len(eval_mesh.loop_triangles) == 0:
            return

        if decimated and obj.get("cwe_preserve_height"):
            # Quadric collapse may move the lowest sole or crown past its
            # source plane. Restore the measured local height on each LOD.
            source_z = [v.co.z for v in obj.data.vertices]
            reduced_z = [v.co.z for v in eval_mesh.vertices]
            low, high = min(reduced_z), max(reduced_z)
            if high > low:
                bottom = min(source_z)
                scale = (max(source_z) - bottom) / (high - low)
                for v in eval_mesh.vertices:
                    v.co.z = bottom + (v.co.z - low) * scale

        if decimated and "cwe_foot_stations_y" in obj:
            seat_feet(eval_mesh, obj["cwe_foot_stations_y"])

        if args.match_lod_bounds and lod_idx > 0:
            # Edge collapses can push a foot below ground or move a swim pivot.
            # Fit the evaluated mesh before transforming its tangent frame.
            # A collapse can leave loose vertices outside the indexed surface.
            used = {i for tri in eval_mesh.loop_triangles for i in tri.vertices}
            points = [xform @ eval_mesh.vertices[i].co for i in used]
            lo = Vector(tuple(min(p[k] for p in points) for k in range(3)))
            hi = Vector(tuple(max(p[k] for p in points) for k in range(3)))
            stretch = [(asset_hi[k] - asset_lo[k]) / (hi[k] - lo[k])
                       if hi[k] - lo[k] > 1e-8 else 1.0 for k in range(3)]
            xform = (Matrix.Translation(asset_lo) @ Matrix.Diagonal(Vector((*stretch, 1.0)))
                     @ Matrix.Translation(-lo) @ xform)

        has_uv = len(eval_mesh.uv_layers) > 0
        uv_layer = eval_mesh.uv_layers.active.data if has_uv else None
        has_tangents = False
        if has_uv:
            try:
                eval_mesh.calc_tangents()
                has_tangents = True
            except RuntimeError:
                has_tangents = False

        surface_normals = eval_mesh.attributes.get("cwe_surface_normal")
        nmat = xform.to_3x3().inverted_safe().transposed()
        tmat = xform.to_3x3()
        det_neg = xform.determinant() < 0.0

        # Deduplicate split vertices by (v_index, quant_normal, quant_tangent, quant_uv) per object.
        local_vmap: dict[tuple, int] = {}
        verts = eval_mesh.vertices
        loops = eval_mesh.loops

        if rig:
            # Decimate evaluates interpolated deform groups on the reduced mesh.
            groups = {g.index: bone_indices[g.name] for g in obj.vertex_groups if g.name in bone_indices}
            rigid_joint = bone_indices.get(obj.parent_bone, 0) if obj.parent_type == "BONE" else 0
            weights = []
            for v in verts:
                ranked = sorted(((g.weight, groups[g.group]) for g in v.groups
                                 if g.group in groups and g.weight > 0), reverse=True)[:4]
                ranked = ranked or [(1.0, rigid_joint)]
                total = sum(w for w, _ in ranked)
                ranked.extend([(0.0, 0)] * (4 - len(ranked)))
                weights.append(struct.pack("<4H4f", *(j for _, j in ranked), *(w / total for w, _ in ranked)))

        morph = morph_sources[obj]
        if morph and decimated:
            nearest = [morph[0].find(v.co)[1] for v in verts]
        if tag_regions:
            explicit = {g.index: REGION_GROUPS[g.name] for g in obj.vertex_groups if g.name in REGION_GROUPS}
            inferred = {g.index: bone_region(g.name) for g in obj.vertex_groups
                        if args.tag_body_regions and g.name in bone_indices}
            regions = []
            authored = point_tags[obj]
            for v in verts:
                if authored:
                    # Decimation interpolates float attributes; sample the original
                    # categorical tag instead of rounding interpolated bit values.
                    source = authored[1].find(v.co)[1] if decimated else v.index
                    region = authored[0][source]
                    if region != 15:
                        regions.append(region)
                        continue
                region = 15
                for mapping in (explicit, inferred):
                    totals = {}
                    for g in v.groups:
                        r = mapping.get(g.group, 15)
                        if r != 15 and g.weight > 0:
                            totals[r] = totals.get(r, 0) + g.weight
                    if totals:
                        region = max(totals, key=totals.get)
                        break
                if region == 15 and args.tag_body_regions and obj.parent_type == "BONE":
                    region = bone_region(obj.parent_bone)
                regions.append(region)

        for tri in eval_mesh.loop_triangles:
            mat_slot = tri.material_index
            mat_idx = obj_materials[mat_slot] if mat_slot < len(obj_materials) else obj_materials[0]
            bucket = mat_buckets.setdefault(mat_idx, [])
            l_indices = tri.loops
            if det_neg:
                l_indices = (l_indices[0], l_indices[2], l_indices[1])

            for li in l_indices:
                lp = loops[li]
                vi = lp.vertex_index
                p_world = xform @ verts[vi].co
                p_local = p_world - pivot

                if lod_idx == 0:
                    for k in range(3):
                        if p_local[k] < part_bounds_lo[part_idx][k]:
                            part_bounds_lo[part_idx][k] = p_local[k]
                        if p_local[k] > part_bounds_hi[part_idx][k]:
                            part_bounds_hi[part_idx][k] = p_local[k]
                        if p_world[k] < asset_lo[k]:
                            asset_lo[k] = p_world[k]
                        if p_world[k] > asset_hi[k]:
                            asset_hi[k] = p_world[k]

                normal = surface_normals.data[vi].vector if surface_normals else lp.normal
                n_vec = nmat @ normal
                if n_vec.length_squared < 1e-12:
                    n_vec = Vector((0.0, 1.0, 0.0))
                else:
                    n_vec.normalize()

                if has_tangents:
                    t_vec = (tmat @ lp.tangent)
                    # Project first so zero tangents on collapsed UV triangles
                    # use the same perpendicular fallback as parallel tangents.
                    t_vec = t_vec - n_vec * n_vec.dot(t_vec)
                    if t_vec.length_squared < 1e-12:
                        ref = Vector((0.0, 1.0, 0.0)) if abs(n_vec.y) < 0.9 else Vector((1.0, 0.0, 0.0))
                        t_vec = n_vec.cross(ref)
                    t_vec.normalize()
                    tw = -float(lp.bitangent_sign) if det_neg else float(lp.bitangent_sign)
                    if tw == 0.0:
                        tw = 1.0
                else:
                    ref = Vector((0.0, 1.0, 0.0)) if abs(n_vec.y) < 0.9 else Vector((1.0, 0.0, 0.0))
                    t_vec = ref.cross(n_vec).normalized()
                    tw = 1.0

                if has_uv:
                    uv = uv_layer[li].uv
                    u, v = float(uv.x), float(1.0 - uv.y)
                else:
                    u, v = 0.0, 0.0

                vkey = (
                    vi,
                    round(n_vec.x, 4), round(n_vec.y, 4), round(n_vec.z, 4),
                    round(t_vec.x, 3), round(t_vec.y, 3), round(t_vec.z, 3), int(tw > 0),
                    round(u, 5), round(v, 5),
                )
                g_idx = local_vmap.get(vkey)
                if g_idx is None:
                    g_idx = vertex_count
                    local_vmap[vkey] = g_idx
                    all_vertices.extend(struct.pack(
                        "<12f",
                        p_local.x, p_local.y, p_local.z,
                        n_vec.x, n_vec.y, n_vec.z,
                        t_vec.x, t_vec.y, t_vec.z, tw,
                        u, v,
                    ))
                    if rig:
                        skin_vertices.extend(weights[vi])
                    if tag_regions:
                        region_stream.append(regions[vi])
                    if morph:
                        source = nearest[vi] if decimated else vi
                        loop = morph[1][source] if decimated else li
                        for name, (positions, normals) in morph[2].items():
                            if source in positions:
                                morph_streams[name].extend(struct.pack("<I6f", g_idx, *positions[source], *normals[loop]))
                    vertex_count += 1
                bucket.append(g_idx)

    for lod_idx, budget in enumerate(lod_budgets):
        ratio = 1.0 if (budget == 0 or total_raw_tris <= budget) else max(0.002, budget / float(total_raw_tris))
        first_sub = len(submeshes)
        lod_tris = 0

        for part_idx, part in enumerate(parts_spec):
            pivot = part["pivot"]
            mat_buckets: dict[int, list[int]] = {}

            for o in part["objects"]:
                obj_mats = [extract_material(m) for m in o.data.materials] if o.data.materials else [extract_material(None)]
                xform = WORLD_XFORM @ o.matrix_world

                if ratio < 0.985 and len(o.data.polygons) >= 12:
                    dup = o.copy()
                    dup.data = o.data.copy()
                    bpy.context.scene.collection.objects.link(dup)
                    dec = dup.modifiers.new("CookLOD", "DECIMATE")
                    dec.decimate_type = "COLLAPSE"
                    dec.ratio = ratio
                    dec.delimit = {"UV", "MATERIAL", "SHARP"}
                    dec.use_collapse_triangulate = True
                    ev_dg = bpy.context.evaluated_depsgraph_get()
                    ev = dup.evaluated_get(ev_dg)
                    me = ev.to_mesh()
                    try:
                        pack_mesh_eval(o, me, xform, pivot, obj_mats, part_idx, lod_idx, mat_buckets, decimated=True)
                    finally:
                        ev.to_mesh_clear()
                        tmp_mesh = dup.data
                        bpy.data.objects.remove(dup, do_unlink=True)
                        bpy.data.meshes.remove(tmp_mesh)
                else:
                    ev = o.evaluated_get(depsgraph)
                    me = ev.to_mesh()
                    try:
                        pack_mesh_eval(o, me, xform, pivot, obj_mats, part_idx, lod_idx, mat_buckets)
                    finally:
                        ev.to_mesh_clear()

            for mat_idx in sorted(mat_buckets.keys()):
                inds = mat_buckets[mat_idx]
                if not inds:
                    continue
                first_idx = len(all_indices)
                all_indices.extend(inds)
                submeshes.append((lod_idx, part_idx, mat_idx, first_idx, len(inds)))
                lod_tris += len(inds) // 3

        lod_ranges.append((first_sub, len(submeshes) - first_sub))
        lod_tri_counts.append(lod_tris)

    # Fix empty parts' bounds cleanly.
    for i in range(len(parts_spec)):
        if part_bounds_lo[i].x > 1e8:
            part_bounds_lo[i] = Vector((0, 0, 0))
            part_bounds_hi[i] = Vector((0, 0, 0))

    center = (asset_lo + asset_hi) * 0.5
    bound_radius = max(0.01, (asset_hi - center).length)

    # --- Serialize CWEPBR1 Binary ---
    # Header:
    #   char[8] magic = "CWEPBR1\0"
    #   uint32 version = 1
    #   uint32 flags = 0
    #   uint32 lodCount, partCount, materialCount, textureCount, submeshCount, vertexCount, indexCount
    #   float boundsLow[3], boundsHigh[3], center[3], radius
    # Sections:
    #   1) lodCount * (uint32 firstSubmesh, uint32 submeshCount)
    #   2) partCount * (int32 parentIdx, float pivot[3], float low[3], float high[3], uint32 nameLen, char name[])
    #   3) materialCount * (
    #        float baseColor[4], float metallic, float roughness, float emissive[3],
    #        float normalScale, float occlusionStrength, float alphaCutoff,
    #        uint32 alphaMode, uint32 doubleSided,
    #        int32 albedoTex, int32 normalTex, int32 ormTex, int32 emissiveTex,
    #        uint32 nameLen, char name[]
    #      )
    #   4) textureCount * (uint32 width, uint32 height, uint32 channels, uint32 isSrgb, uint32 byteLen, uint8 png[])
    #   5) submeshCount * (uint32 lod, uint32 partIdx, uint32 matIdx, uint32 firstIdx, uint32 idxCount)
    #   6) vertexCount * 48B PbrVertex
    #   7) indexCount * 4B uint32
    # v2 tail: bone/clip counts, 24-byte skin vertices, named bones, then named
    # clips (duration, rate, frameCount) with frame-major local TRS (3+4+3 floats).
    # Extension order is fixed: named sparse morphs, one region byte per vertex,
    # then model + color-presence bits (+ optional RGB triples) per material.
    pkg_flags = FLAG_SKINNED if rig else 0
    if morph_streams:
        pkg_flags |= FLAG_MORPH_TARGETS
    if tag_regions:
        pkg_flags |= FLAG_BODY_REGION_MASK
    if any(m["profile"] or any(m["profile_colors"]) for m in mat_list):
        pkg_flags |= FLAG_MATERIAL_PROFILES
    version = VERSION_SKINNED if pkg_flags else VERSION
    if args.organic_detail or args.preset == "tree":
        pkg_flags |= FLAG_ORGANIC_DETAIL
    if args.wind_sway or args.preset == "tree":
        pkg_flags |= FLAG_WIND_SWAY

    buf = bytearray()
    buf.extend(MAGIC)
    buf.extend(struct.pack(
        "<9I10f",
        version,
        pkg_flags,
        len(lod_ranges),
        len(parts_spec),
        len(mat_list),
        len(tex_blobs),
        len(submeshes),
        vertex_count,
        len(all_indices),
        asset_lo.x, asset_lo.y, asset_lo.z,
        asset_hi.x, asset_hi.y, asset_hi.z,
        center.x, center.y, center.z,
        bound_radius,
    ))
    for first_sub, sub_count in lod_ranges:
        buf.extend(struct.pack("<2I", first_sub, sub_count))
    for i, part in enumerate(parts_spec):
        name_b = part["name"].encode("utf-8")
        pv = part["pivot"]
        lo, hi = part_bounds_lo[i], part_bounds_hi[i]
        buf.extend(struct.pack(
            "<i9fI",
            part["parent_idx"],
            pv.x, pv.y, pv.z,
            lo.x, lo.y, lo.z,
            hi.x, hi.y, hi.z,
            len(name_b),
        ))
        buf.extend(name_b)
    for m in mat_list:
        name_b = m["name"].encode("utf-8")
        buf.extend(struct.pack(
            "<12f2I4iI",
            m["baseColor"][0], m["baseColor"][1], m["baseColor"][2], m["baseColor"][3],
            m["metallic"], m["roughness"],
            m["emissive"][0], m["emissive"][1], m["emissive"][2],
            m["normalScale"], m["occlusionStrength"], m["alphaCutoff"],
            m["alphaMode"], m["doubleSided"],
            m["albedoTex"], m["normalTex"], m["ormTex"], m["emissiveTex"],
            len(name_b),
        ))
        buf.extend(name_b)
    for tb in tex_blobs:
        png = tb["png"]
        buf.extend(struct.pack(
            "<5I",
            tb["width"], tb["height"], tb["channels"], 1 if tb["is_srgb"] else 0, len(png),
        ))
        buf.extend(png)
    for sm in submeshes:
        buf.extend(struct.pack("<5I", *sm))
    buf.extend(all_vertices)
    buf.extend(struct.pack(f"<{len(all_indices)}I", *all_indices))

    if rig:
        skeleton, clips = pack_skeleton(rig, bones, bone_indices, WORLD_XFORM)
        buf.extend(struct.pack("<2I", len(bones), len(clips)))
        buf.extend(skin_vertices)
        buf.extend(skeleton)

    if morph_streams:
        buf.extend(struct.pack("<I", len(morph_streams)))
        for name, deltas in morph_streams.items():
            buf.extend(pack_name(name))
            buf.extend(struct.pack("<I", len(deltas) // 28))
            buf.extend(deltas)
    if tag_regions:
        buf.extend(region_stream)
    if pkg_flags & FLAG_MATERIAL_PROFILES:
        for m in mat_list:
            colors = m["profile_colors"]
            buf.extend(struct.pack("<BB", m["profile"], sum(1 << i for i,c in enumerate(colors) if c is not None)))
            for color in colors:
                if color is not None:
                    buf.extend(struct.pack("<3f", *color))
    out_path.write_bytes(buf)

    # Write sidecar JSON report for inspection & asset tracking.
    src_sha = hashlib.sha256(src_path.read_bytes()).hexdigest()
    out_sha = hashlib.sha256(buf).hexdigest()
    report = {
        "format": "CWEPBR1",
        "version": version,
        "flags": pkg_flags,
        "organic_detail": bool(pkg_flags & FLAG_ORGANIC_DETAIL),
        "wind_sway": bool(pkg_flags & FLAG_WIND_SWAY),
        "source": str(src_path),
        "source_sha256": src_sha,
        "output": str(out_path),
        "output_sha256": out_sha,
        "bytes": len(buf),
        "scale_applied": round(scale, 6),
        "bounds_m": {
            "low": [round(asset_lo.x, 4), round(asset_lo.y, 4), round(asset_lo.z, 4)],
            "high": [round(asset_hi.x, 4), round(asset_hi.y, 4), round(asset_hi.z, 4)],
            "size": [
                round(asset_hi.x - asset_lo.x, 4),
                round(asset_hi.y - asset_lo.y, 4),
                round(asset_hi.z - asset_lo.z, 4),
            ],
            "radius": round(bound_radius, 4),
        },
        "raw_triangles": total_raw_tris,
        "lod_triangles": lod_tri_counts,
        "morph_targets": {name: len(data) // 28 for name, data in morph_streams.items()},
        "vertices": vertex_count,
        "indices": len(all_indices),
        "submeshes": len(submeshes),
        "parts": [
            {
                "index": i,
                "name": p["name"],
                "parent": p["parent_idx"],
                "pivot_m": [round(p["pivot"].x, 4), round(p["pivot"].y, 4), round(p["pivot"].z, 4)],
            }
            for i, p in enumerate(parts_spec)
        ],
        "materials": [
            {
                "index": i,
                "name": m["name"],
                "baseColor": [round(x, 3) for x in m["baseColor"]],
                "metallic": round(m["metallic"], 3),
                "roughness": round(m["roughness"], 3),
                "shadingModel": SHADING_MODELS[m["profile"]],
                "alphaMode": ["OPAQUE", "MASK", "BLEND"][m["alphaMode"]],
                "textures": {
                    "albedo": m["albedoTex"],
                    "normal": m["normalTex"],
                    "orm": m["ormTex"],
                    "emissive": m["emissiveTex"],
                },
            }
            for i, m in enumerate(mat_list)
        ],
        "textures": [
            {
                "index": i,
                "width": tb["width"],
                "height": tb["height"],
                "channels": tb["channels"],
                "srgb": tb["is_srgb"],
                "png_bytes": len(tb["png"]),
            }
            for i, tb in enumerate(tex_blobs)
        ],
    }
    if rig:
        report.update(bones=[b.name for b in bones], clips=clips)
    report_path = out_path.with_suffix(out_path.suffix + ".json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"Cooked {out_path} ({len(buf) / 1024:.1f} KiB) | "
        f"LOD tris: {lod_tri_counts} (raw {total_raw_tris}) | "
        f"{len(parts_spec)} parts, {len(mat_list)} mats, {len(tex_blobs)} textures | "
        f"size {[round(asset_hi[k]-asset_lo[k], 2) for k in range(3)]} m"
    )


def main() -> int:
    if not in_blender():
        return relaunch_in_blender()
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = parse_args(argv)
    run_cook(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
