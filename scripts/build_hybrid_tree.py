#!/usr/bin/env python3
"""Assemble a hybrid hero tree: Tripo-sculpted cathedral trunk + procedural photographed canopy & pods.

Usage:
    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \
      -P scripts/build_hybrid_tree.py -- assets/trees/tripo/vault-trunk-hero.glb assets/trees/tripo/vault-trunk-hybrid.glb
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
ROSETTE_DIR = ROOT / "third_party/rosette_leaves"
BARK_DIR = ROOT / "third_party/forest_bark"


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-8)


def radial_xy(angle: float) -> np.ndarray:
    return np.array([math.cos(angle), math.sin(angle), 0.0], dtype=np.float64)


class PolyBuilder:
    def __init__(self) -> None:
        self.verts: list[np.ndarray] = []
        self.uvs: list[np.ndarray] = []
        self.faces: list[tuple[int, int, int]] = []
        self.count = 0

    def add_mesh(self, pts: np.ndarray, uv: np.ndarray, tris: np.ndarray) -> None:
        base = self.count
        self.verts.append(pts.astype(np.float32))
        self.uvs.append(uv.astype(np.float32))
        for f in tris:
            self.faces.append((int(f[0]) + base, int(f[1]) + base, int(f[2]) + base))
        self.count += len(pts)

    def to_blender_object(self, name: str, material: bpy.types.Material) -> bpy.types.Object:
        all_v = np.concatenate(self.verts, axis=0)
        all_uv = np.concatenate(self.uvs, axis=0)
        me = bpy.data.meshes.new(name)
        bm = bmesh.new()
        bm_verts = [bm.verts.new((float(p[0]), float(p[1]), float(p[2]))) for p in all_v]
        uv_layer = bm.loops.layers.uv.new("UVMap")
        for i0, i1, i2 in self.faces:
            try:
                face = bm.faces.new((bm_verts[i0], bm_verts[i1], bm_verts[i2]))
                face.smooth = True
                for loop, vi in zip(face.loops, (i0, i1, i2)):
                    # Flip V for Blender/glTF image space consistency with Color.jpg
                    loop[uv_layer].uv = (float(all_uv[vi, 0]), float(1.0 - all_uv[vi, 1]))
            except ValueError:
                pass
        bm.to_mesh(me)
        bm.free()
        me.materials.append(material)
        me.update()
        obj = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(obj)
        return obj


def add_blade(
    builder: PolyBuilder,
    origin: np.ndarray,
    forward: np.ndarray,
    lateral: np.ndarray,
    length: float,
    half_width: float,
    pitch: float,
    droop: float,
    twist: float,
    phase: float,
    profile: np.ndarray,
    sections: int = 8,
) -> None:
    """Keeled, arched 3D leaf blade mapped to a photographed rosette_leaves outline (Z-up)."""
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    t = np.linspace(0.0, 1.0, max(2, sections) + 1)[:, None]
    s = np.array([[-1.0, 0.0, 1.0]])
    arch = np.sin(math.pi * t)
    ring = profile[np.rint(t[:, 0] * (len(profile) - 1)).astype(int)]
    left, rib, right, v = [x[:, None] for x in ring.T]
    widths = np.where(s < 0.0, rib - left, right - rib)
    norm = np.max(np.maximum(rib - left, right - rib))
    extent = half_width * (0.44 * arch**0.72 + 0.56 * widths / max(0.001, norm))
    extent[[0, -1]] = 0.0
    across = s * extent
    roll = 0.16 * math.sin(phase) + twist * t + 0.10 * np.sin(4.0 * t + phase)
    fold = extent * (0.20 * np.abs(s) + 0.09 * s * s * np.sin(7.0 * t + phase))

    center = (
        origin[None, None, :]
        + (length * t)[:, :, None] * forward[None, None, :]
        + (length * (pitch * t + 0.15 * arch - droop * t * t))[:, :, None] * up[None, None, :]
        + (length * 0.12 * arch * twist)[:, :, None] * lateral[None, None, :]
    )
    pos = (
        center
        + (across * np.cos(roll) - fold * np.sin(roll))[:, :, None] * lateral[None, None, :]
        + (across * np.sin(roll) + fold * np.cos(roll))[:, :, None] * up[None, None, :]
    )
    u_coord = rib + s * widths
    v_coord = np.broadcast_to(v, u_coord.shape)
    uv_grid = np.stack([u_coord, v_coord], axis=-1)

    pts = np.concatenate([pos[0, 1:2], pos[1:-1].reshape(-1, 3), pos[-1, 1:2]], axis=0)
    uvs = np.concatenate([uv_grid[0, 1:2], uv_grid[1:-1].reshape(-1, 2), uv_grid[-1, 1:2]], axis=0)

    last = len(pts) - 1
    faces = [[0, 2, 1], [0, 3, 2]]
    for j in range(1, sections - 1):
        a = 1 + (j - 1) * 3
        faces.extend([
            [a, a + 1, a + 4],
            [a, a + 4, a + 3],
            [a + 1, a + 2, a + 5],
            [a + 1, a + 5, a + 4],
        ])
    faces.extend([[last - 3, last - 2, last], [last - 2, last - 1, last]])
    # Flip triangle winding so front-face (+gl_FrontFacing) points skyward (+Z)
    # and back-face (!gl_FrontFacing) faces downward for the crimson lower epidermis.
    tris = np.asarray(faces, dtype=np.int32)[:, [0, 2, 1]]
    builder.add_mesh(pts, uvs, tris)


def add_compound_spray(
    builder: PolyBuilder,
    profiles: list[np.ndarray],
    origin: np.ndarray,
    angle: float,
    length: float,
    width: float,
    pitch: float,
    droop: float,
    twist: float,
    phase: float,
    specimen: int,
) -> None:
    """Staggered compound leaflet spray with terminal blade."""
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    fwd = radial_xy(angle)
    side = radial_xy(angle + math.pi * 0.5)

    def stalk_pt(f: float) -> np.ndarray:
        return (
            origin
            + (length * f) * fwd
            + (length * (pitch * f + 0.18 * math.sin(math.pi * f) - droop * f * f)) * up
            + (0.11 * length * math.sin(math.pi * f) * twist) * side
        )

    pairs = 5
    for j in range(pairs):
        for flank in (-1.0, 1.0):
            f = 0.12 + 0.78 * (j + 0.22 * (flank + 1.0)) / pairs
            reach = width * (0.85 + 0.85 * math.sin(f * math.pi) ** 0.7) * (1.0 - 0.38 * f)
            d = unit(fwd * (0.52 + 0.55 * f) + side * flank)
            lat = np.cross(d, up)
            lat = unit(lat)
            add_blade(
                builder,
                stalk_pt(f),
                d,
                lat,
                length=reach,
                half_width=reach * (0.17 + 0.05 * f),
                pitch=pitch * (1.0 - f) * 0.30 + 0.18 * flank * math.cos(phase + j),
                droop=0.22 + 0.16 * f,
                twist=twist * 0.4 + flank * 0.22,
                phase=phase + j * 0.73 + flank,
                profile=profiles[(specimen + j) % len(profiles)],
                sections=4,
            )
    add_blade(
        builder,
        stalk_pt(0.88),
        fwd,
        side,
        length=width * 1.15,
        half_width=width * 0.24,
        pitch=-0.18,
        droop=0.30,
        twist=twist,
        phase=phase,
        profile=profiles[specimen % len(profiles)],
        sections=5,
    )


def add_tube(
    builder: PolyBuilder,
    pts: np.ndarray,
    radii: np.ndarray,
    sides: int = 7,
) -> None:
    """Tapered organic branchlet / cord tube."""
    n = len(pts)
    tangents = unit(np.gradient(pts, axis=0))
    verts = []
    uvs = []
    faces = []
    arc = 0.0
    prev_n = None
    for i in range(n):
        if i > 0:
            arc += float(np.linalg.norm(pts[i] - pts[i - 1]))
        t = tangents[i]
        ref = np.array([0.0, 0.0, 1.0]) if abs(t[2]) < 0.92 else np.array([1.0, 0.0, 0.0])
        if prev_n is None:
            u = unit(np.cross(ref, t))
        else:
            u = unit(prev_n - t * np.dot(prev_n, t))
        v = np.cross(t, u)
        prev_n = u
        for s in range(sides + 1):
            ang = 2.0 * math.pi * s / sides
            p = pts[i] + radii[i] * (math.cos(ang) * u + math.sin(ang) * v)
            verts.append(p)
            uvs.append([s / sides, arc * 0.35])
    stride = sides + 1
    for i in range(n - 1):
        for s in range(sides):
            a = i * stride + s
            b = a + 1
            c = a + stride
            d = c + 1
            faces.append([a, b, d])
            faces.append([a, d, c])
    builder.add_mesh(np.asarray(verts), np.asarray(uvs), np.asarray(faces, dtype=np.int32))


def add_pod(builder: PolyBuilder, anchor: np.ndarray, cord_len: float, pod_r: float, rng: np.random.Generator) -> None:
    """Slender hanging cord + teardrop golden spore pod."""
    # Cord
    t = np.linspace(0.0, 1.0, 6)
    sway = rng.uniform(-0.12, 0.12, size=2)
    c_pts = np.stack([
        anchor[0] + sway[0] * np.sin(math.pi * t),
        anchor[1] + sway[1] * np.sin(math.pi * t),
        anchor[2] - cord_len * t,
    ], axis=-1)
    add_tube(builder, c_pts, np.linspace(0.032, 0.022, 6), sides=5)

    # Teardrop lantern pod at bottom of cord
    tip = c_pts[-1]
    rings = 7
    sides = 8
    z_prof = np.linspace(0.0, 1.0, rings)
    r_prof = pod_r * np.sin(math.pi * z_prof) ** 0.72 * (0.72 + 0.45 * z_prof)
    r_prof[0] = 0.02
    r_prof[-1] = 0.005
    p_pts = np.stack([
        np.full(rings, tip[0]),
        np.full(rings, tip[1]),
        tip[2] - z_prof * (pod_r * 2.5),
    ], axis=-1)
    add_tube(builder, p_pts, r_prof, sides=sides)


def make_crown_material() -> bpy.types.Material:
    mat = bpy.data.materials.new("hybrid_crown")
    mat.use_nodes = True
    mat.use_backface_culling = False
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")

    tex_col = nt.nodes.new("ShaderNodeTexImage")
    tex_col.image = bpy.data.images.load(str(ROSETTE_DIR / "Color.jpg"), check_existing=True)
    tex_col.image.colorspace_settings.name = "sRGB"
    nt.links.new(tex_col.outputs["Color"], bsdf.inputs["Base Color"])

    tex_rgh = nt.nodes.new("ShaderNodeTexImage")
    tex_rgh.image = bpy.data.images.load(str(ROSETTE_DIR / "Roughness.jpg"), check_existing=True)
    tex_rgh.image.colorspace_settings.name = "Non-Color"
    nt.links.new(tex_rgh.outputs["Color"], bsdf.inputs["Roughness"])

    tex_nrm = nt.nodes.new("ShaderNodeTexImage")
    tex_nrm.image = bpy.data.images.load(str(ROSETTE_DIR / "NormalGL.jpg"), check_existing=True)
    tex_nrm.image.colorspace_settings.name = "Non-Color"
    nrm = nt.nodes.new("ShaderNodeNormalMap")
    nrm.inputs["Strength"].default_value = 0.85
    nt.links.new(tex_nrm.outputs["Color"], nrm.inputs["Color"])
    nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_twig_material() -> bpy.types.Material:
    mat = bpy.data.materials.new("hybrid_twigs")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if (BARK_DIR / "albedo.png").exists():
        tex_col = nt.nodes.new("ShaderNodeTexImage")
        tex_col.image = bpy.data.images.load(str(BARK_DIR / "albedo.png"), check_existing=True)
        tex_col.image.colorspace_settings.name = "sRGB"
        nt.links.new(tex_col.outputs["Color"], bsdf.inputs["Base Color"])
        tex_nrm = nt.nodes.new("ShaderNodeTexImage")
        tex_nrm.image = bpy.data.images.load(str(BARK_DIR / "normal.png"), check_existing=True)
        tex_nrm.image.colorspace_settings.name = "Non-Color"
        nrm = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(tex_nrm.outputs["Color"], nrm.inputs["Color"])
        nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])
    else:
        bsdf.inputs["Base Color"].default_value = (0.09, 0.075, 0.055, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.86
    return mat


def make_pod_material() -> bpy.types.Material:
    mat = bpy.data.materials.new("hybrid_pods")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.68, 0.48, 0.18, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.52
    return mat


def build(src_glb: Path, out_glb: Path) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(src_glb))

    # Normalize Tripo trunk to 24.0 m height, yaw -90 deg (front hollow -> -Y_B = +Z_E), base at Z=0
    roots = [o for o in bpy.data.objects if o.parent is None]
    pivot = bpy.data.objects.new("TrunkPivot", None)
    bpy.context.scene.collection.objects.link(pivot)
    for o in roots:
        o.parent = pivot
    pivot.rotation_euler = Euler((0.0, 0.0, math.radians(-90.0)), "XYZ")
    bpy.context.view_layer.update()

    pts = []
    for obj in bpy.data.objects:
        if obj.type == "MESH":
            for c in obj.bound_box:
                pts.append(obj.matrix_world @ Vector(c))
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    s = 24.0 / max(mx.z - mn.z, 1e-4)
    pivot.scale = (s, s, s)
    bpy.context.view_layer.update()

    pts = []
    for obj in bpy.data.objects:
        if obj.type == "MESH":
            for c in obj.bound_box:
                pts.append(obj.matrix_world @ Vector(c))
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    ctr = (mn + mx) * 0.5
    pivot.location += Vector((-ctr.x, -ctr.y, -mn.z))
    bpy.context.view_layer.update()

    # Bake normalized transform onto trunk mesh
    bpy.ops.object.select_all(action="DESELECT")
    for obj in list(bpy.data.objects):
        if obj.type == "MESH":
            mw = obj.matrix_world.copy()
            obj.parent = None
            obj.matrix_world = mw
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.data.objects.remove(pivot, do_unlink=True)

    profiles = [np.asarray(p, dtype=np.float64) for p in json.loads((ROSETTE_DIR / "outlines.json").read_text())]
    rng = np.random.default_rng(4519)

    crown = PolyBuilder()
    twigs = PolyBuilder()
    pods = PolyBuilder()

    # Exact living bough tips measured on normalized vault-trunk-hero.glb (leaving broken golden snag at (+4.2,+3.8,22.0) bare!)
    # Format: (anchor_xyz, out_azimuth_deg, spread_radius, blade_scale, tier_name)
    bough_anchors = [
        # High central & upper-left cathedral crown dome
        (np.array([-4.05,  1.75, 23.60]), 155.0, 2.8, 1.15, "top"),
        (np.array([-1.48,  2.45, 22.85]),  95.0, 2.9, 1.20, "top"),
        (np.array([-3.40,  1.90, 21.30]), 140.0, 2.6, 1.05, "upper"),
        (np.array([-2.75,  2.15, 20.00]), 120.0, 2.5, 1.00, "upper"),
        # Wide sweeping left bough & forks
        (np.array([-8.00, -0.72, 19.50]), 185.0, 3.6, 1.22, "mid"),
        (np.array([-5.95,  0.45, 20.15]), 168.0, 3.0, 1.08, "mid"),
        (np.array([-6.15, -1.15, 18.75]), 205.0, 3.1, 1.06, "mid"),
        # Wide sweeping right bough & forks
        (np.array([ 7.90, -0.65, 20.10]),  -5.0, 3.7, 1.24, "mid"),
        (np.array([ 6.12, -1.65, 19.90]), -22.0, 3.2, 1.10, "mid"),
        (np.array([ 6.08, -0.15, 18.55]),   8.0, 3.0, 1.04, "mid"),
        # Rear broad boughs
        (np.array([-1.48,  4.10, 20.05]),  95.0, 3.2, 1.12, "mid"),
        (np.array([ 2.48,  3.75, 18.60]),  55.0, 2.9, 1.04, "mid"),
        (np.array([ 4.05,  3.95, 19.85]),  42.0, 2.8, 1.02, "mid"),
        # Front-leaning canopy eyebrows (frame above hollow without hiding hollow!)
        (np.array([-3.05, -1.05, 19.05]), 230.0, 2.8, 1.02, "front"),
        (np.array([-1.55, -2.45, 19.05]), 260.0, 3.0, 1.06, "front"),
        (np.array([ 1.80, -1.85, 18.80]), 295.0, 2.7, 0.98, "front"),
    ]

    for b_idx, (anchor, az_deg, spread, bscale, tier) in enumerate(bough_anchors):
        base_ang = math.radians(az_deg)
        # Grow 2-3 arching woody secondary extension limbs per anchor
        n_limbs = 3 if tier in ("mid", "top") else 2
        for k in range(n_limbs):
            fan = (k - (n_limbs - 1) * 0.5) * 0.62 + float(rng.uniform(-0.15, 0.15))
            ang = base_ang + fan
            d = radial_xy(ang)
            limb_len = spread * float(rng.uniform(0.85, 1.20))
            rise = float(rng.uniform(0.65, 1.45)) if tier == "top" else float(rng.uniform(0.15, 0.85))
            droop = float(rng.uniform(0.35, 0.85))
            t = np.linspace(0.0, 1.0, 6)
            # Start 0.35 m tucked INSIDE the sculpted Tripo bough so zero floating gaps!
            start = anchor - d * 0.35 - np.array([0.0, 0.0, 0.15])
            pts_t = (
                start[None, :]
                + (limb_len * t)[:, None] * d[None, :]
                + (rise * np.sin(math.pi * 0.65 * t) - droop * t * t)[:, None] * np.array([[0.0, 0.0, 1.0]])
            )
            add_tube(twigs, pts_t, np.linspace(0.24, 0.055, 6), sides=6)

            tip = pts_t[-1]
            mid = pts_t[3]

            # Rosette of broad overarching photographed umbrella blades at each twig tip
            n_blades = 7 if tier in ("mid", "top") else 5
            for j in range(n_blades):
                b_ang = ang + (j - (n_blades - 1) * 0.5) * (math.pi * 1.45 / max(1, n_blades - 1)) + float(rng.uniform(-0.18, 0.18))
                fwd = radial_xy(b_ang)
                lat = radial_xy(b_ang + math.pi * 0.5)
                blen = float(rng.uniform(3.1, 4.9)) * bscale
                bw = blen * float(rng.uniform(0.24, 0.33))
                add_blade(
                    crown,
                    origin=tip - fwd * 0.18 + np.array([0.0, 0.0, float(rng.uniform(-0.15, 0.25))]),
                    forward=fwd,
                    lateral=lat,
                    length=blen,
                    half_width=bw,
                    pitch=float(rng.uniform(0.18, 0.48)) if tier == "top" else float(rng.uniform(0.06, 0.32)),
                    droop=float(rng.uniform(0.26, 0.48)),
                    twist=float(rng.uniform(-0.22, 0.22)),
                    phase=float(rng.uniform(0.0, 6.28)),
                    profile=profiles[(b_idx + k + j) % len(profiles)],
                    sections=7,
                )

            # 1-2 feathery compound leaflet sprays extending from outer twig tip / mid-shoulder
            for s_i in range(2 if tier == "mid" else 1):
                s_ang = ang + (s_i - 0.5) * 0.72 + float(rng.uniform(-0.2, 0.2))
                add_compound_spray(
                    crown,
                    profiles,
                    origin=tip if s_i == 0 else mid,
                    angle=s_ang,
                    length=float(rng.uniform(3.4, 4.8)) * bscale,
                    width=float(rng.uniform(0.85, 1.25)) * bscale,
                    pitch=float(rng.uniform(0.08, 0.28)),
                    droop=float(rng.uniform(0.24, 0.42)),
                    twist=float(rng.uniform(-0.25, 0.25)),
                    phase=float(rng.uniform(0.0, 6.28)),
                    specimen=(b_idx + k + s_i) % len(profiles),
                )

            # Hang golden spore pods underneath wide mid/front limbs
            if tier in ("mid", "front") and rng.random() < 0.58:
                pod_anchor = mid + np.array([0.0, 0.0, -0.05])
                add_pod(pods, pod_anchor, cord_len=float(rng.uniform(1.6, 3.4)), pod_r=float(rng.uniform(0.22, 0.34)), rng=rng)

    # Create Blender mesh objects for canopy, twigs, pods
    crown_obj = crown.to_blender_object("HybridCrown", make_crown_material())
    twigs_obj = twigs.to_blender_object("HybridTwigs", make_twig_material())
    pods_obj = pods.to_blender_object("HybridPods", make_pod_material())

    print(
        f"Hybrid canopy built: crown={len(crown_obj.data.polygons)} tris, "
        f"twigs={len(twigs_obj.data.polygons)} tris, pods={len(pods_obj.data.polygons)} tris"
    )

    out_glb.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_glb),
        export_format="GLB",
        export_yup=True,
        export_texcoords=True,
        export_normals=True,
        export_tangents=False,
        export_materials="EXPORT",
    )
    print(f"Exported {out_glb} ({out_glb.stat().st_size / 1048576:.2f} MiB)")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1 :]
    build(Path(argv[0]).resolve(), Path(argv[1]).resolve())
