#!/usr/bin/env python3
"""Author and cook the Phase 2F modular shared-skeleton human wardrobe.

Produces a complete set of modular CWEPBR1 v2 assets in assets/characters/cooked/
sharing one canonical 22-bone skeleton and synchronized GPU morph targets
(muscle, weight, jaw_width, brow_heavy, height_prop, blink):

  - hero-body.pbrbin          (Photorealistic head/neck/hands + region-masked under-body + 15 clips)
  - hero-eyes.pbrbin          (Anatomical wet cornea eyeballs with iris-centered UV disk)
  - hero-hair.pbrbin          (Swept hair + feathered alpha-hash hairline cards)
  - hero-hair-tucked.pbrbin   (Beanie-compatible lower hair trim)
  - outfit-street-{top,bottom,footwear}.pbrbin   (Casual Street: bomber jacket, jeans, sneakers)
  - outfit-survey-{top,bottom,footwear}.pbrbin   (Field Survey Gear: expedition jacket, cargo/belt, field boots)
  - outfit-alpine-{top,bottom,footwear,headgear}.pbrbin (Alpine Expedition: baffled parka, storm pants, alpine boots, beanie+goggles)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def run_blender_cmd(args: list[str], quiet: bool = False) -> None:
    cmd = ["blender", "-b", "--threads", "6", "--factory-startup", "--python-exit-code", "1", *args]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL if quiet else None)


def in_blender() -> bool:
    try:
        import bpy  # noqa: F401
        return True
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# Smooth analytical anatomical morph field (shared across ALL wardrobe slots)
# ---------------------------------------------------------------------------

def smoothstep(edge0, edge1, x):
    import numpy as np
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def gauss(x, mu, sigma):
    import numpy as np
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def evaluate_morph_deltas(xyz, normals, include_blink: bool = False):
    """Evaluate continuous 3D anatomical morph deltas in Blender bind space (+Z up, -Y fwd, +X left).

    Because every wardrobe slot samples this exact same continuous field at its
    bind-space coordinates, Body, Eyes, Hair, Headgear, Top, Bottom, and Footwear
    deform in 100% lockstep with zero garment poke-through across all presets.
    """
    import numpy as np

    x = xyz[:, 0]
    y = xyz[:, 1]
    z = xyz[:, 2]
    ax = np.abs(x)
    sx = np.sign(x)

    deltas = {}

    # 1. muscle: broadens delts/shoulders/chest/arms/quads, V-taper waist, stronger traps/neck
    d_muscle = np.zeros_like(xyz)
    # Torso & chest breadth/depth (z ~ 1.06 .. 1.50)
    chest_z = gauss(z, 1.32, 0.14)
    shoulder_z = gauss(z, 1.43, 0.09)
    waist_z = gauss(z, 1.00, 0.09)
    # Deltoid / shoulder outward flare
    delt_mask = shoulder_z * smoothstep(0.08, 0.24, ax) * (1.0 - smoothstep(0.32, 0.44, ax))
    d_muscle[:, 0] += sx * (0.022 * chest_z * smoothstep(0.02, 0.16, ax) + 0.026 * delt_mask)
    d_muscle[:, 2] += 0.014 * delt_mask + 0.008 * gauss(z, 1.48, 0.05) * smoothstep(0.04, 0.14, ax)
    # Chest anterior/posterior fullness (pectorals & upper back)
    torso_core = chest_z * (1.0 - smoothstep(0.16, 0.28, ax))
    d_muscle[:, 1] += np.where(y < 0.0, -0.020, 0.014) * torso_core * smoothstep(0.02, 0.11, np.abs(y))
    # Subtle athletic V-taper at waist
    waist_core = waist_z * (1.0 - smoothstep(0.16, 0.25, ax))
    d_muscle[:, 0] -= sx * 0.007 * waist_core * smoothstep(0.04, 0.15, ax)
    # Arms (upper arm & forearm radial hypertrophy around arm axis)
    arm_mask = smoothstep(0.20, 0.28, ax) * smoothstep(0.86, 0.96, z) * (1.0 - smoothstep(1.44, 1.52, z))
    # Arm centerline approximately goes from (0.20, 0.02, 1.44) -> (0.40, 0.0, 0.93)
    arm_t = np.clip((1.44 - z) / 0.51, 0.0, 1.0)
    arm_cx = sx * (0.20 + 0.20 * arm_t)
    arm_cy = 0.015 * (1.0 - arm_t)
    arm_rx = x - arm_cx
    arm_ry = y - arm_cy
    arm_r = np.sqrt(arm_rx * arm_rx + arm_ry * arm_ry) + 1e-5
    arm_gain = 0.013 * arm_mask * (1.0 - 0.35 * arm_t)
    d_muscle[:, 0] += (arm_rx / arm_r) * arm_gain
    d_muscle[:, 1] += (arm_ry / arm_r) * arm_gain
    # Quads & calves hypertrophy around leg axes (x ~ +-0.105)
    leg_mask = smoothstep(0.14, 0.22, z) * (1.0 - smoothstep(0.86, 0.96, z))
    thigh_z = gauss(z, 0.66, 0.16)
    calf_z = gauss(z, 0.32, 0.10)
    leg_cx = sx * 0.115
    leg_cy = 0.025
    leg_rx = x - leg_cx
    leg_ry = y - leg_cy
    leg_r = np.sqrt(leg_rx * leg_rx + leg_ry * leg_ry) + 1e-5
    leg_gain = leg_mask * (0.015 * thigh_z + 0.008 * calf_z)
    d_muscle[:, 0] += (leg_rx / leg_r) * leg_gain
    d_muscle[:, 1] += (leg_ry / leg_r) * leg_gain
    # Stronger neck/traps
    neck_m = gauss(z, 1.50, 0.055) * (1.0 - smoothstep(0.09, 0.16, ax))
    d_muscle[:, 0] += sx * 0.006 * neck_m * smoothstep(0.01, 0.06, ax)
    d_muscle[:, 1] += np.sign(y) * 0.004 * neck_m * smoothstep(0.01, 0.06, np.abs(y))
    deltas["muscle"] = d_muscle

    # 2. weight: heavier trunk, waist, hips, thighs, fuller neck & cheeks (feet stay planted at z=0)
    d_weight = np.zeros_like(xyz)
    trunk_z = smoothstep(0.74, 0.92, z) * (1.0 - smoothstep(1.42, 1.54, z))
    belly_z = gauss(z, 1.03, 0.17)
    hip_z = gauss(z, 0.88, 0.14)
    trunk_core = trunk_z * (1.0 - smoothstep(0.20, 0.34, ax))
    d_weight[:, 0] += sx * (0.028 * belly_z + 0.024 * hip_z + 0.016 * chest_z) * smoothstep(0.02, 0.18, ax) * (1.0 - smoothstep(0.26, 0.40, ax))
    # Belly protrudes more anteriorly (-Y) than posteriorly (+Y)
    front_w = np.where(y < 0.0, 1.25, 0.65)
    d_weight[:, 1] += np.sign(y) * front_w * (0.032 * belly_z + 0.018 * hip_z + 0.014 * chest_z) * trunk_core * smoothstep(0.01, 0.10, np.abs(y))
    # Fuller arms & thighs
    d_weight[:, 0] += (arm_rx / arm_r) * (0.011 * arm_mask)
    d_weight[:, 1] += (arm_ry / arm_r) * (0.011 * arm_mask)
    d_weight[:, 0] += (leg_rx / leg_r) * (0.016 * leg_mask * (0.7 + 0.3 * thigh_z))
    d_weight[:, 1] += (leg_ry / leg_r) * (0.016 * leg_mask * (0.7 + 0.3 * thigh_z))
    # Fuller neck & lower cheeks
    cheek_m = gauss(z, 1.585, 0.045) * smoothstep(0.02, 0.075, ax) * (1.0 - smoothstep(0.085, 0.11, ax))
    d_weight[:, 0] += sx * 0.0055 * cheek_m
    d_weight[:, 1] -= 0.0035 * cheek_m * smoothstep(-0.04, -0.10, y)
    d_weight[:, 0] += sx * 0.007 * neck_m * smoothstep(0.01, 0.06, ax)
    d_weight[:, 1] += np.sign(y) * 0.006 * neck_m * smoothstep(0.01, 0.06, np.abs(y))
    deltas["weight"] = d_weight

    # 3. jaw_width: widens mandible corners & squares chin cleanly
    d_jaw = np.zeros_like(xyz)
    jaw_z = gauss(z, 1.568, 0.036) * (1.0 - smoothstep(1.62, 1.655, z)) * smoothstep(1.50, 1.535, z)
    jaw_y = smoothstep(0.02, -0.05, y)
    d_jaw[:, 0] += sx * 0.0105 * jaw_z * jaw_y * smoothstep(0.012, 0.055, ax)
    # Slight chin forward projection & squaring
    chin_m = gauss(z, 1.545, 0.022) * smoothstep(-0.07, -0.115, y) * (1.0 - smoothstep(0.035, 0.07, ax))
    d_jaw[:, 1] -= 0.006 * chin_m
    d_jaw[:, 2] -= 0.003 * chin_m
    deltas["jaw_width"] = d_jaw

    # 4. brow_heavy: projects supraorbital brow ridge & thickens cheekbones subtly
    d_brow = np.zeros_like(xyz)
    brow_m = gauss(z, 1.682, 0.018) * smoothstep(-0.065, -0.105, y) * (1.0 - smoothstep(0.060, 0.090, ax))
    d_brow[:, 1] -= 0.0075 * brow_m
    d_brow[:, 2] -= 0.0025 * brow_m
    # Slight nasal bridge / malar prominence
    malar_m = gauss(z, 1.630, 0.020) * smoothstep(0.025, 0.055, ax) * smoothstep(-0.06, -0.10, y)
    d_brow[:, 0] += sx * 0.0035 * malar_m
    d_brow[:, 1] -= 0.0030 * malar_m
    deltas["brow_heavy"] = d_brow

    # 5. height_prop: subtle lean/tall limb proportion shift (feet remain strictly at z = 0)
    d_height = np.zeros_like(xyz)
    # Smoothly lifts above ankles (+3.8 cm at crown at weight 1.0) while narrowing slightly
    lift = smoothstep(0.06, 0.90, z) * 0.028 + smoothstep(0.90, 1.75, z) * 0.012
    d_height[:, 2] += lift
    d_height[:, 0] -= sx * 0.008 * smoothstep(0.12, 0.40, z) * (1.0 - smoothstep(1.50, 1.60, z)) * smoothstep(0.03, 0.22, ax)
    deltas["height_prop"] = d_height

    # 6. blink: smooth upper eyelid closure over the wet cornea (Body face only!)
    if include_blink:
        d_blink = np.zeros_like(xyz)
        for ex, ey, ez in ((0.033, -0.103, 1.658), (-0.041, -0.101, 1.658)):
            dx = (x - ex) / 0.0155
            dy_front = smoothstep(-0.088, -0.098, y)
            # Upper lid: z in [ez - 0.002, ez + 0.013] moves downward (-0.0085m) & slightly forward
            up_w = np.exp(-0.5 * dx * dx) * gauss(z, ez + 0.0055, 0.0045) * dy_front
            d_blink[:, 2] -= 0.0085 * up_w
            d_blink[:, 1] -= 0.0018 * up_w
            # Lower lid: slight upward rise (+0.0018m)
            lo_w = np.exp(-0.5 * dx * dx) * gauss(z, ez - 0.0050, 0.0030) * dy_front
            d_blink[:, 2] += 0.0018 * lo_w
        deltas["blink"] = d_blink

    return deltas


def add_shape_keys(obj, include_blink: bool = False):
    """Bake canonical morph targets onto obj as Blender Shape Keys."""
    import numpy as np

    mesh = obj.data
    n = len(mesh.vertices)
    if n == 0:
        return
    xyz = np.empty((n, 3), dtype=np.float32)
    normals = np.empty((n, 3), dtype=np.float32)
    mesh.vertices.foreach_get("co", xyz.ravel())
    mesh.vertices.foreach_get("normal", normals.ravel())
    deltas = evaluate_morph_deltas(xyz, normals, include_blink=include_blink)

    if obj.data.shape_keys:
        obj.shape_key_clear()
    obj.shape_key_add(name="Basis", from_mix=False)
    for name, delta in deltas.items():
        if float(np.max(np.abs(delta))) < 1e-5:
            continue
        key = obj.shape_key_add(name=name, from_mix=False)
        key.value = 0.0
        key.data.foreach_set("co", np.ascontiguousarray(xyz + delta, dtype=np.float32).ravel())


# ---------------------------------------------------------------------------
# Procedural high-craft PBR textures (Iris/Sclera, Hair Cards, Fabric Weaves)
# ---------------------------------------------------------------------------

def _encode_png_rgba(rgba_f32) -> bytes:
    """Encode a top-down HxWx4 float32 [0..1] array to lossless RGBA PNG bytes."""
    import struct
    import zlib
    import numpy as np

    u8 = np.clip(np.rint(rgba_f32 * 255.0), 0, 255).astype(np.uint8)
    h, w, ch = u8.shape
    assert ch == 4

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag)
        crc = zlib.crc32(payload, crc) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    rows = u8.reshape((h, w * 4))
    raw = np.empty((h, w * 4 + 1), dtype=np.uint8)
    raw[:, 0] = 0
    raw[:, 1:] = rows
    idat = zlib.compress(raw.tobytes(), level=5)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def save_packed_image(name: str, rgba_f32, tmp: Path, colorspace: str = "sRGB"):
    """Write a top-down HxWx4 float32 array directly to PNG, load in Blender, and pack."""
    import bpy

    out_png = tmp / f"{name}.png"
    raw = _encode_png_rgba(rgba_f32)
    out_png.write_bytes(raw)
    img = bpy.data.images.load(str(out_png), check_existing=False)
    img.name = name
    try:
        img.colorspace_settings.name = colorspace
    except Exception:
        pass
    img.pack()
    return img


def make_pbr_material(
    name: str,
    albedo_img,
    normal_img,
    orm_img,
    shading_model: str = "standard",
    roughness_factor: float = 1.0,
    metallic_factor: float = 1.0,
    normal_scale: float = 1.0,
    alpha_mode: str = "OPAQUE",
    double_sided: bool = False,
    specular_tint=None,
    subsurface_color=None,
):
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.use_backface_culling = not double_sided
    mat["cwe_shading_model"] = shading_model
    mat["cwe_roughness_factor"] = float(roughness_factor)
    mat["cwe_metallic_factor"] = float(metallic_factor)
    if specular_tint is not None:
        mat["cwe_specular_tint"] = tuple(specular_tint)
    if subsurface_color is not None:
        mat["cwe_subsurface_color"] = tuple(subsurface_color)

    tree = mat.node_tree
    bsdf = tree.nodes["Principled BSDF"]

    if albedo_img is not None:
        tex_a = tree.nodes.new("ShaderNodeTexImage")
        tex_a.image = albedo_img
        tree.links.new(tex_a.outputs["Color"], bsdf.inputs["Base Color"])
        if alpha_mode == "MASK":
            tree.links.new(tex_a.outputs["Alpha"], bsdf.inputs["Alpha"])
            mat.blend_method = "CLIP" if hasattr(mat, "blend_method") else "OPAQUE"

    if orm_img is not None:
        tex_o = tree.nodes.new("ShaderNodeTexImage")
        tex_o.image = orm_img
        sep = tree.nodes.new("ShaderNodeSeparateColor")
        tree.links.new(tex_o.outputs["Color"], sep.inputs["Color"])
        tree.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        tree.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
        # Connect AO via glTF Material Output or unused Mix so find_ao_texture finds it
        mix = tree.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.label = "Occlusion"
        mix.inputs[0].default_value = 0.0
        tree.links.new(sep.outputs["Red"], mix.inputs[6])

    if normal_img is not None:
        tex_n = tree.nodes.new("ShaderNodeTexImage")
        tex_n.image = normal_img
        nmap = tree.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = normal_scale
        tree.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
        tree.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def generate_eye_textures(tmp: Path):
    """Generate photorealistic 512x512 iris-centered UV disk textures (limbus at r=0.24)."""
    import numpy as np

    size = 512
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx + 0.5) / size - 0.5
    v = (yy + 0.5) / size - 0.5
    r = np.sqrt(u * u + v * v)
    ang = np.arctan2(v, u)

    # Sclera base: warm natural off-white with subtle outer pink/vascular tint
    sclera = np.zeros((size, size, 3), dtype=np.float32)
    edge = smoothstep(0.24, 0.48, r)
    sclera[..., 0] = 0.88 - 0.14 * edge
    sclera[..., 1] = 0.85 - 0.22 * edge
    sclera[..., 2] = 0.81 - 0.26 * edge
    # Delicate capillary veining near periphery
    vein = np.sin(ang * 19.0 + r * 32.0) * np.sin(ang * 7.0 - r * 18.0)
    vein_mask = smoothstep(0.30, 0.46, r) * smoothstep(0.65, 0.95, vein) * 0.14
    sclera[..., 0] += vein_mask * 0.35
    sclera[..., 1] -= vein_mask * 0.22
    sclera[..., 2] -= vein_mask * 0.24

    # Iris stroma: rich hazel-amber-brown radial fibers + collarette + dark limbal ring
    fibers = (
        0.5
        + 0.26 * np.sin(ang * 48.0 + 3.0 * np.sin(ang * 11.0 + r * 22.0))
        + 0.16 * np.sin(ang * 97.0 - r * 45.0)
        + 0.12 * np.cos(ang * 143.0 + r * 60.0)
    )
    fibers = np.clip(fibers, 0.0, 1.0)
    # Collarette ring around r = 0.145
    collarette = np.exp(-((r - 0.142) / 0.024) ** 2)
    inner_amber = np.array([0.42, 0.25, 0.10], dtype=np.float32)
    outer_hazel = np.array([0.21, 0.14, 0.075], dtype=np.float32)
    dark_crypt = np.array([0.07, 0.045, 0.025], dtype=np.float32)

    radial_t = smoothstep(0.085, 0.235, r)[..., None]
    iris = inner_amber * (1.0 - radial_t) + outer_hazel * radial_t
    iris = iris * (0.68 + 0.55 * fibers[..., None])
    iris += collarette[..., None] * np.array([0.14, 0.09, 0.03], dtype=np.float32)
    iris = iris * (1.0 - 0.35 * (1.0 - fibers[..., None])) + dark_crypt * 0.35 * (1.0 - fibers[..., None])

    # Dark limbal ring at r = 0.235
    limbus = np.exp(-((r - 0.236) / 0.014) ** 2)[..., None]
    iris = iris * (1.0 - 0.72 * limbus) + np.array([0.035, 0.032, 0.030], dtype=np.float32) * (0.72 * limbus)

    # Blend iris into sclera cleanly at r = 0.242
    iris_mask = 1.0 - smoothstep(0.232, 0.248, r)[..., None]
    rgb = sclera * (1.0 - iris_mask) + iris * iris_mask

    # Deep black pupil at r < 0.084
    pupil_mask = 1.0 - smoothstep(0.076, 0.086, r)[..., None]
    rgb = rgb * (1.0 - pupil_mask) + np.array([0.012, 0.012, 0.014], dtype=np.float32) * pupil_mask

    albedo = np.ones((size, size, 4), dtype=np.float32)
    albedo[..., :3] = np.clip(rgb, 0.0, 1.0)

    # Wet glossy ORM: AO=1.0 (slight darkening at outer edge), Roughness=0.045, Metallic=0.0
    orm = np.ones((size, size, 4), dtype=np.float32)
    orm[..., 0] = 1.0 - 0.20 * smoothstep(0.32, 0.50, r)
    orm[..., 1] = 0.045
    orm[..., 2] = 0.0

    # Subtle concave iris normal inside cornea
    nrm = np.zeros((size, size, 4), dtype=np.float32)
    nrm[..., 0] = 0.5 + 0.08 * np.cos(ang) * (fibers - 0.5) * iris_mask[..., 0]
    nrm[..., 1] = 0.5 + 0.08 * np.sin(ang) * (fibers - 0.5) * iris_mask[..., 0]
    nrm[..., 2] = 1.0
    nrm[..., 3] = 1.0

    return (
        save_packed_image("hero_eye_albedo", albedo, tmp, "sRGB"),
        save_packed_image("hero_eye_normal", nrm, tmp, "Non-Color"),
        save_packed_image("hero_eye_orm", orm, tmp, "Non-Color"),
    )


def generate_hair_card_textures(tmp: Path):
    """Generate crisp multi-strand hair card RGBA + normal + ORM textures for alpha-hash cards."""
    import numpy as np

    size = 512
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / size
    v = yy / size  # 0=root, 1=tip

    # Multi-frequency vertical hair strands with subtle natural wave
    wave = 0.018 * np.sin(v * 9.0 + u * 6.0)
    uw = u + wave
    s1 = 0.5 + 0.5 * np.sin(uw * 110.0 + 1.4 * np.sin(uw * 17.0))
    s2 = 0.5 + 0.5 * np.sin(uw * 260.0 + 2.1 * np.cos(uw * 29.0))
    s3 = 0.5 + 0.5 * np.sin(uw * 490.0 - v * 3.0)
    strand = 0.45 * s1 + 0.35 * s2 + 0.20 * s3

    # Taper envelope: dense at root/middle, feathered tapered tips at v->1 and edges u->0/1
    edge_u = smoothstep(0.03, 0.22, u) * (1.0 - smoothstep(0.78, 0.97, u))
    tip_cut = 1.0 - smoothstep(0.55, 0.98, v + 0.25 * (1.0 - s1))
    root_fade = smoothstep(0.0, 0.12, v)
    alpha = np.clip((strand * 1.15 - 0.18) * edge_u * tip_cut * (0.45 + 0.55 * root_fade), 0.0, 1.0)

    # Rich dark warm chestnut-brown hair color matching hero-street-male scalp
    root_col = np.array([0.075, 0.052, 0.038], dtype=np.float32)
    tip_col = np.array([0.155, 0.105, 0.072], dtype=np.float32)
    base = root_col * (1.0 - v[..., None]) + tip_col * v[..., None]
    albedo = np.ones((size, size, 4), dtype=np.float32)
    albedo[..., :3] = np.clip(base * (0.72 + 0.56 * strand[..., None]), 0.0, 1.0)
    albedo[..., 3] = alpha

    # Normal map with horizontal strand curvature
    dx = np.gradient(strand, axis=1) * 6.0
    nrm = np.zeros((size, size, 4), dtype=np.float32)
    nrm[..., 0] = np.clip(0.5 + dx * 0.45, 0.0, 1.0)
    nrm[..., 1] = 0.5
    nrm[..., 2] = 0.96
    nrm[..., 3] = 1.0

    orm = np.ones((size, size, 4), dtype=np.float32)
    orm[..., 0] = 0.55 + 0.45 * v
    orm[..., 1] = 0.42 + 0.18 * (1.0 - strand)
    orm[..., 2] = 0.0

    return (
        save_packed_image("hero_haircard_albedo", albedo, tmp, "sRGB"),
        save_packed_image("hero_haircard_normal", nrm, tmp, "Non-Color"),
        save_packed_image("hero_haircard_orm", orm, tmp, "Non-Color"),
    )


def generate_fabric_textures(
    name: str,
    base_rgb: tuple[float, float, float],
    accent_rgb: tuple[float, float, float],
    rough_base: float,
    metallic_base: float,
    pattern: str,
    tmp: Path,
    size: int = 1024,
):
    """Generate crisp tileable 1K/2K calibrated PBR cloth/leather/ripstop/knit textures."""
    import numpy as np

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / size
    v = yy / size

    # Multi-octave deterministic pseudo-noise
    def pnoise(freq, seed):
        ang1 = 2.0 * math.pi * (u * freq + seed * 0.37)
        ang2 = 2.0 * math.pi * (v * freq + seed * 0.71)
        return 0.5 + 0.25 * np.sin(ang1 + 0.6 * np.sin(ang2)) + 0.25 * np.cos(ang2 - 0.6 * np.cos(ang1))

    macro = 0.5 * pnoise(3, 1.1) + 0.3 * pnoise(7, 2.3) + 0.2 * pnoise(15, 4.7)
    height = np.zeros((size, size), dtype=np.float32)
    col_mix = np.zeros((size, size), dtype=np.float32)
    rough = np.full((size, size), rough_base, dtype=np.float32)
    ao = np.ones((size, size), dtype=np.float32)

    if pattern == "canvas":
        # Fine heavy waxed tactical canvas weave + subtle twill micro-grain (no coarse grid!)
        wx = np.sin(2.0 * math.pi * u * 260.0)
        wy = np.sin(2.0 * math.pi * v * 260.0)
        twill = np.sin(2.0 * math.pi * (u * 180.0 + v * 180.0))
        weave = 0.45 * (wx * wy) + 0.35 * twill + 0.20 * (macro - 0.5) * 2.0
        height = 0.14 * weave + 0.18 * (macro - 0.5)
        col_mix = np.clip(0.16 * (macro - 0.35) + 0.04 * weave, 0.0, 1.0)
        rough = np.clip(rough_base + 0.10 * (macro - 0.5) - 0.03 * weave, 0.52, 0.96)
        ao = np.clip(0.94 + 0.06 * weave, 0.65, 1.0)

    elif pattern == "ripstop":
        # Ultra-fine technical ripstop nylon micro-grid (sub-millimetre authentic sheen)
        gx = np.exp(-((np.abs((u * 192.0) % 1.0 - 0.5)) / 0.10) ** 2)
        gy = np.exp(-((np.abs((v * 192.0) % 1.0 - 0.5)) / 0.10) ** 2)
        grid = np.maximum(gx, gy)
        micro = 0.5 * np.sin(2.0 * math.pi * u * 384.0) * np.sin(2.0 * math.pi * v * 384.0)
        height = 0.16 * grid + 0.08 * micro + 0.18 * (macro - 0.5)
        col_mix = np.clip(0.05 * grid + 0.18 * (macro - 0.4), 0.0, 1.0)
        rough = np.clip(rough_base - 0.04 * grid + 0.08 * (macro - 0.5), 0.38, 0.92)
        ao = np.clip(0.96 - 0.04 * grid + 0.04 * (macro - 0.5), 0.72, 1.0)

    elif pattern == "leather":
        # Oiled full-grain weathered expedition leather (boots, utility belt, pouches)
        grain = 0.45 * pnoise(48, 3.1) + 0.35 * pnoise(96, 5.7) + 0.20 * pnoise(192, 8.3)
        creases = np.abs(np.sin(2.0 * math.pi * (u * 5.0 + 0.3 * np.sin(2.0 * math.pi * v * 3.0))))
        scuff = smoothstep(0.60, 0.85, macro)
        height = 0.40 * grain + 0.35 * creases + 0.25 * macro
        col_mix = np.clip(0.45 * scuff + 0.20 * (1.0 - creases), 0.0, 1.0)
        rough = np.clip(rough_base + 0.18 * scuff - 0.10 * (1.0 - grain), 0.32, 0.88)
        ao = np.clip(0.84 + 0.16 * creases, 0.55, 1.0)

    elif pattern == "knit":
        # Heavy ribbed expedition wool beanie knit
        rib = 0.5 + 0.5 * np.sin(2.0 * math.pi * u * 48.0)
        yarn = 0.5 + 0.5 * np.sin(2.0 * math.pi * (v * 96.0 + 0.35 * rib))
        height = 0.65 * rib + 0.35 * yarn
        col_mix = np.clip(0.28 * (1.0 - rib) + 0.18 * yarn, 0.0, 1.0)
        rough = np.clip(rough_base + 0.08 * (1.0 - rib), 0.78, 0.98)
        ao = np.clip(0.68 + 0.32 * rib, 0.48, 1.0)

    elif pattern == "fur":
        # Mottled wolf-grey / taupe expedition parka hood fur trim
        strand = 0.5 * pnoise(64, 1.9) + 0.5 * np.sin(2.0 * math.pi * u * 180.0 + 3.0 * macro)
        height = 0.6 * strand + 0.4 * macro
        col_mix = np.clip(0.55 * macro + 0.35 * strand, 0.0, 1.0)
        rough = np.full((size, size), 0.88, dtype=np.float32)
        ao = np.clip(0.62 + 0.38 * strand, 0.45, 1.0)

    elif pattern == "metal":
        # Brushed gunmetal / brass hardware
        brush = 0.5 + 0.5 * np.sin(2.0 * math.pi * v * 220.0 + 0.8 * macro)
        height = 0.22 * brush + 0.15 * macro
        col_mix = np.clip(0.22 * (1.0 - brush), 0.0, 1.0)
        rough = np.clip(rough_base + 0.10 * (1.0 - brush), 0.16, 0.52)
        ao = np.clip(0.92 + 0.08 * brush, 0.75, 1.0)

    b_col = np.array(base_rgb, dtype=np.float32)
    a_col = np.array(accent_rgb, dtype=np.float32)
    rgb = b_col * (1.0 - col_mix[..., None]) + a_col * col_mix[..., None]
    rgb *= (0.88 + 0.24 * macro[..., None])

    albedo = np.ones((size, size, 4), dtype=np.float32)
    albedo[..., :3] = np.clip(rgb, 0.0, 1.0)

    # Tangent-space normal from height gradients
    gy = np.gradient(height, axis=0) * 4.5
    gx = np.gradient(height, axis=1) * 4.5
    nz = np.ones_like(gx)
    inv = 1.0 / np.sqrt(gx * gx + gy * gy + nz * nz)
    nrm = np.ones((size, size, 4), dtype=np.float32)
    nrm[..., 0] = np.clip(0.5 - gx * inv * 0.5, 0.0, 1.0)
    nrm[..., 1] = np.clip(0.5 + gy * inv * 0.5, 0.0, 1.0)
    nrm[..., 2] = np.clip(0.5 + nz * inv * 0.5, 0.0, 1.0)

    orm = np.ones((size, size, 4), dtype=np.float32)
    orm[..., 0] = np.clip(ao, 0.0, 1.0)
    orm[..., 1] = np.clip(rough, 0.04, 1.0)
    orm[..., 2] = float(metallic_base)

    return (
        save_packed_image(f"{name}_albedo", albedo, tmp, "sRGB"),
        save_packed_image(f"{name}_normal", nrm, tmp, "Non-Color"),
        save_packed_image(f"{name}_orm", orm, tmp, "Non-Color"),
    )


def rasterize_uv_xyz(mesh_obj, dim: int = 1024):
    """Build a crisp top-down dim x dim x 3 array of Blender 3D coordinates per UV texel."""
    import numpy as np

    mesh = mesh_obj.data
    mesh.calc_loop_triangles()
    uv_layer = mesh.uv_layers.active.data
    n_tris = len(mesh.loop_triangles)
    verts = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.vertices.foreach_get("co", verts.ravel())

    # Accumulate triangle centroid XYZ into coarse 256x256 UV grid then dilate & upsample cleanly
    gdim = 256
    acc = np.zeros((gdim, gdim, 3), dtype=np.float32)
    cnt = np.zeros((gdim, gdim), dtype=np.float32)

    tri_u = np.empty((n_tris, 3), dtype=np.float32)
    tri_v = np.empty((n_tris, 3), dtype=np.float32)
    tri_p = np.empty((n_tris, 3, 3), dtype=np.float32)
    for i, tri in enumerate(mesh.loop_triangles):
        for k in range(3):
            uv = uv_layer[tri.loops[k]].uv
            tri_u[i, k] = uv.x
            tri_v[i, k] = 1.0 - uv.y  # top-down matching image array
            tri_p[i, k] = verts[tri.vertices[k]]

    # Sample 4 barycentric points per triangle (3 corners + centroid) for dense coverage
    barys = ((0.333, 0.333, 0.334), (0.7, 0.15, 0.15), (0.15, 0.7, 0.15), (0.15, 0.15, 0.7))
    for w0, w1, w2 in barys:
        uu = np.clip((tri_u[:, 0] * w0 + tri_u[:, 1] * w1 + tri_u[:, 2] * w2) * gdim, 0, gdim - 1).astype(np.int32)
        vv = np.clip((tri_v[:, 0] * w0 + tri_v[:, 1] * w1 + tri_v[:, 2] * w2) * gdim, 0, gdim - 1).astype(np.int32)
        pp = tri_p[:, 0] * w0 + tri_p[:, 1] * w1 + tri_p[:, 2] * w2
        np.add.at(acc, (vv, uu), pp)
        np.add.at(cnt, (vv, uu), 1.0)

    valid = cnt > 0
    xyz = np.zeros((gdim, gdim, 3), dtype=np.float32)
    xyz[valid] = acc[valid] / cnt[valid, None]
    # Fast 6-pass dilation fills UV padding/gutters cleanly
    for _ in range(8):
        missing = ~valid
        if not missing.any():
            break
        nb_sum = np.zeros_like(xyz)
        nb_cnt = np.zeros((gdim, gdim), dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sv = np.roll(np.roll(valid, dy, axis=0), dx, axis=1)
            sx = np.roll(np.roll(xyz, dy, axis=0), dx, axis=1)
            nb_sum += sx * sv[..., None]
            nb_cnt += sv.astype(np.float32)
        fill = missing & (nb_cnt > 0)
        xyz[fill] = nb_sum[fill] / nb_cnt[fill, None]
        valid |= fill

    # Upsample cleanly to dim x dim via repeat + box smooth
    rep = dim // gdim
    out = np.repeat(np.repeat(xyz, rep, axis=0), rep, axis=1)
    return out


def recolor_tripo_textures(
    src_obj,
    name: str,
    target_rgb: tuple[float, float, float],
    accent_rgb: tuple[float, float, float],
    rough_lo: float,
    rough_hi: float,
    pattern: str,
    tmp: Path,
    zone_painter=None,
):
    """Recalibrate Tripo's real 4K photogrammetry fold/crease textures to a new fabric material.

    Preserves all scanned cloth wrinkles, normal folds, and ambient occlusion creases while
    re-grading albedo + subtle millimetre fabric weave + crisp UV-baked color-block panels.
    """
    import numpy as np
    from isolate_tripo_hair import pixels

    src_mat = src_obj.data.materials[0]
    tree = src_mat.node_tree
    col_img = next(n.image for n in tree.nodes if n.type == "TEX_IMAGE" and "Color" in n.image.name)
    orm_img = next(n.image for n in tree.nodes if n.type == "TEX_IMAGE" and "ORM" in n.image.name)
    nrm_img = next(n.image for n in tree.nodes if n.type == "TEX_IMAGE" and "Normal" in n.image.name)

    def load_resized(img, dim=1024):
        copy = img.copy()
        if copy.size[0] != dim or copy.size[1] != dim:
            copy.scale(dim, dim)
        data = pixels(copy, {}).copy()
        import bpy
        bpy.data.images.remove(copy)
        return data[::-1, :, :]

    col = load_resized(col_img, 1024)
    orm = load_resized(orm_img, 1024)
    nrm = load_resized(nrm_img, 1024)

    lum_lin = np.clip(0.2126 * col[..., 0] + 0.7152 * col[..., 1] + 0.0722 * col[..., 2], 0.0, 1.0)
    lum = np.power(lum_lin, 1.0 / 2.2)
    fold = np.clip((lum - 0.14) / 0.42, 0.35, 1.35)

    h, w, _ = col.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w, yy / h

    # Authentic fine sub-millimetre fabric weave (zero large waffle grid!)
    if pattern == "ripstop":
        gx = np.exp(-((np.abs((u * 320.0) % 1.0 - 0.5)) / 0.10) ** 2)
        gy = np.exp(-((np.abs((v * 320.0) % 1.0 - 0.5)) / 0.10) ** 2)
        weave = np.maximum(gx, gy)
    else:
        weave = 0.5 + 0.5 * np.sin(2.0 * math.pi * u * 420.0) * np.sin(2.0 * math.pi * v * 420.0)

    t_col = np.array(target_rgb, dtype=np.float32)
    a_col = np.array(accent_rgb, dtype=np.float32)
    blend_t = np.clip((fold - 0.35) / 0.85, 0.0, 1.0)[..., None]
    tint = a_col * (1.0 - blend_t) + t_col * blend_t
    out_rgb = np.clip(tint * (0.76 + 0.30 * fold[..., None]) * (0.98 + 0.04 * weave[..., None]), 0.0, 1.0)

    out_orm = np.ones((h, w, 4), dtype=np.float32)
    out_orm[..., 0] = np.clip(orm[..., 0] * (0.85 + 0.15 * fold), 0.35, 1.0)
    out_orm[..., 1] = np.clip(rough_lo + (rough_hi - rough_lo) * orm[..., 1] + 0.02 * (1.0 - weave), 0.30, 0.96)
    out_orm[..., 2] = 0.0

    # Apply crisp, anti-aliased UV-baked panel color blocking (zero jagged polygon edges!)
    if zone_painter is not None:
        xyz_map = rasterize_uv_xyz(src_obj, 1024)
        zone_painter(xyz_map, fold, out_rgb, out_orm)

    out_col = np.ones((h, w, 4), dtype=np.float32)
    out_col[..., :3] = np.clip(out_rgb, 0.0, 1.0)

    # Preserve scanned fold normal + delicate fabric micro-weave
    dx = np.gradient(weave, axis=1) * 0.08
    dy = np.gradient(weave, axis=0) * 0.08
    out_nrm = nrm.copy()
    out_nrm[..., 0] = np.clip(out_nrm[..., 0] - dx, 0.0, 1.0)
    out_nrm[..., 1] = np.clip(out_nrm[..., 1] + dy, 0.0, 1.0)
    out_nrm[..., 3] = 1.0

    return (
        save_packed_image(f"{name}_albedo", out_col, tmp, "sRGB"),
        save_packed_image(f"{name}_normal", out_nrm, tmp, "Non-Color"),
        save_packed_image(f"{name}_orm", out_orm, tmp, "Non-Color"),
    )


# ---------------------------------------------------------------------------
# Mesh extraction, weight transfer, and garment sculpting helpers
# ---------------------------------------------------------------------------

def duplicate_obj(src, name: str, keep_surface_normal: bool = False):
    import bpy

    dup = src.copy()
    dup.data = src.data.copy()
    dup.name = name
    bpy.context.scene.collection.objects.link(dup)
    if dup.data.shape_keys:
        dup.shape_key_clear()
    if not keep_surface_normal:
        attr = dup.data.attributes.get("cwe_surface_normal")
        if attr is not None:
            dup.data.attributes.remove(attr)
    return dup


def keep_polygons_by_mask(obj, keep_mask):
    """Delete all polygons where keep_mask is False, cleaning orphan verts/edges."""
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    to_del = [f for i, f in enumerate(bm.faces) if not keep_mask[i]]
    if to_del:
        bmesh.ops.delete(bm, geom=to_del, context="FACES")
    bmesh.ops.delete(bm, geom=[e for e in bm.edges if not e.link_faces], context="EDGES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.normal_update()
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def copy_weights_from_donor(obj, donor, rig, smooth_iters: int = 2):
    """Transfer clean 4-bone canonical skinning weights from donor onto obj."""
    import bpy
    import numpy as np
    from retarget_human_asset import activate

    obj.vertex_groups.clear()
    bones = list(rig.data.bones)
    for b in bones:
        obj.vertex_groups.new(name=b.name)

    activate(obj)
    mod = obj.modifiers.new("WeightTransfer", "DATA_TRANSFER")
    mod.object = donor
    mod.use_vert_data = True
    mod.data_types_verts = {"VGROUP_WEIGHTS"}
    mod.vert_mapping = "POLYINTERP_NEAREST"
    mod.layers_vgroup_select_src = "ALL"
    mod.layers_vgroup_select_dst = "NAME"
    bpy.ops.object.modifier_apply(modifier=mod.name)

    if smooth_iters > 0 and len(obj.data.vertices) > 0:
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.object.vertex_group_smooth(group_select_mode="ALL", factor=0.45, repeat=smooth_iters)
        bpy.ops.object.mode_set(mode="OBJECT")

    # Normalize to top 4 influences, with bone segment proximity fallback for any missed verts
    groups = obj.vertex_groups
    xyz = np.empty((len(obj.data.vertices), 3), dtype=np.float32)
    obj.data.vertices.foreach_get("co", xyz.ravel())
    segs = [(np.array(b.head_local), np.array(b.tail_local)) for b in bones]

    for v in obj.data.vertices:
        ws = sorted(((g.weight, g.group) for g in v.groups if g.weight > 1e-6), reverse=True)
        for _, gi in ws:
            groups[gi].remove([v.index])
        best = ws[:4]
        if not best:
            p = xyz[v.index]
            scores = []
            for bi, (a, b) in enumerate(segs):
                ab = b - a
                t = float(np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-8), 0.1, 0.9))
                d2 = float(np.sum((p - (a + t * ab)) ** 2))
                scores.append((1.0 / (d2 + 0.02 ** 2) ** 2, bi))
            scores.sort(reverse=True)
            best = scores[:4]
        total = sum(w for w, _ in best)
        for w, gi in best:
            groups[gi].add([v.index], w / total, "REPLACE")

    obj.modifiers.clear()
    obj.parent = rig
    obj.matrix_parent_inverse = rig.matrix_world.inverted()
    obj.modifiers.new("Canonical skin", "ARMATURE").object = rig


def bind_rigid_to_bone(obj, rig, bone_name: str):
    """Bind a head/eye/hair/headgear mesh 100% to a single canonical bone."""
    obj.vertex_groups.clear()
    for b in rig.data.bones:
        obj.vertex_groups.new(name=b.name)
    vg = obj.vertex_groups[bone_name]
    if len(obj.data.vertices) > 0:
        vg.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")
    obj.modifiers.clear()
    obj.parent = rig
    obj.matrix_parent_inverse = rig.matrix_world.inverted()
    obj.modifiers.new("Canonical skin", "ARMATURE").object = rig


def assign_box_uvs(obj, scale: float = 2.6):
    """Assign clean seam-free triplanar/box-projected UVs in metres for sculpted accessories."""
    import bmesh

    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    uv_layer = bm.loops.layers.uv.verify()
    for f in bm.faces:
        n = f.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for lp in f.loops:
            co = lp.vert.co
            if az >= ax and az >= ay:
                u, v = co.x * scale, co.y * scale
            elif ax >= ay:
                u, v = co.y * scale, co.z * scale
            else:
                u, v = co.x * scale, co.z * scale
            lp[uv_layer].uv = (u, v)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def add_beveled_box(name, center, size, rot_euler=(0.0, 0.0, 0.0), bevel=0.006, mat=None):
    import bpy

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=center, rotation=rot_euler)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    if bevel > 0.0:
        bmod = obj.modifiers.new("Bevel", "BEVEL")
        bmod.width = bevel
        bmod.segments = 2
        bpy.ops.object.modifier_apply(modifier=bmod.name)
    for p in obj.data.polygons:
        p.use_smooth = True
    assign_box_uvs(obj, scale=4.0)
    if mat:
        obj.data.materials.append(mat)
    return obj


def add_cylinder_part(name, center, radius, depth, rot_euler=(0.0, 0.0, 0.0), segs=24, mat=None):
    import bpy

    bpy.ops.mesh.primitive_cylinder_add(vertices=segs, radius=radius, depth=depth, location=center, rotation=rot_euler)
    obj = bpy.context.active_object
    obj.name = name
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    for p in obj.data.polygons:
        p.use_smooth = True
    assign_box_uvs(obj, scale=4.0)
    if mat:
        obj.data.materials.append(mat)
    return obj


def join_objects(objs, name: str):
    import bpy
    from retarget_human_asset import activate

    objs = [o for o in objs if o is not None and len(o.data.polygons) > 0]
    if not objs:
        raise ValueError(f"No meshes to join for {name}")
    activate(objs[0])
    for o in objs[1:]:
        o.select_set(True)
    if len(objs) > 1:
        bpy.ops.object.join()
    res = bpy.context.active_object
    res.name = name
    return res


def build_ring_collar_or_belt(name, z_lo, z_hi, sample_xyz, radial_offset, thickness, mat, segs=40, max_abs_x=0.22):
    """Build a form-fitting 3D band/collar/belt wrapped cleanly around sampled body cross-sections."""
    import bpy
    import bmesh
    import numpy as np

    ring_pts = sample_xyz[(sample_xyz[:, 2] >= z_lo - 0.015) & (sample_xyz[:, 2] <= z_hi + 0.015) & (np.abs(sample_xyz[:, 0]) < max_abs_x)]
    cx = float(np.median(ring_pts[:, 0]))
    cy = float(np.median(ring_pts[:, 1]))

    angles = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
    radii = np.zeros(segs, dtype=np.float32)
    rel_x = ring_pts[:, 0] - cx
    rel_y = ring_pts[:, 1] - cy
    pt_ang = np.arctan2(rel_y, rel_x) % (2.0 * math.pi)
    pt_r = np.sqrt(rel_x * rel_x + rel_y * rel_y)
    for i, a in enumerate(angles):
        da = np.abs((pt_ang - a + math.pi) % (2.0 * math.pi) - math.pi)
        near = pt_r[da < (2.5 * math.pi / segs)]
        radii[i] = float(np.percentile(near, 90)) if len(near) else min(0.08, max_abs_x * 0.8)
    for _ in range(3):
        radii = 0.25 * np.roll(radii, -1) + 0.50 * radii + 0.25 * np.roll(radii, 1)

    bm = bmesh.new()
    outer_bot, outer_top, inner_bot, inner_top = [], [], [], []
    for i, a in enumerate(angles):
        ca, sa = math.cos(a), math.sin(a)
        ro = float(radii[i]) + radial_offset + thickness
        ri = float(radii[i]) + radial_offset
        outer_bot.append(bm.verts.new((cx + ro * ca, cy + ro * sa, z_lo)))
        outer_top.append(bm.verts.new((cx + ro * ca, cy + ro * sa, z_hi)))
        inner_bot.append(bm.verts.new((cx + ri * ca, cy + ri * sa, z_lo)))
        inner_top.append(bm.verts.new((cx + ri * ca, cy + ri * sa, z_hi)))

    for i in range(segs):
        j = (i + 1) % segs
        bm.faces.new((outer_bot[i], outer_bot[j], outer_top[j], outer_top[i]))
        bm.faces.new((outer_top[i], outer_top[j], inner_top[j], inner_top[i]))
        bm.faces.new((inner_top[i], inner_top[j], inner_bot[j], inner_bot[i]))
        bm.faces.new((inner_bot[i], inner_bot[j], outer_bot[j], outer_bot[i]))

    bm.normal_update()
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    for p in mesh.polygons:
        p.use_smooth = True
    assign_box_uvs(obj, scale=4.5)
    if mat:
        mesh.materials.append(mat)
    return obj


def add_conforming_patch(name, host_obj, center_xyz, u_dir, v_dir, half_u, half_v, thickness, mat, nu=7, nv=7, base_sink=-0.002):
    """Project a softly beveled fabric pocket/pad/flap directly onto host_obj's curved surface."""
    import bpy
    import bmesh
    from mathutils import Vector

    c = Vector(center_xyz)
    u_vec = Vector(u_dir).normalized()
    v_vec = Vector(v_dir).normalized()
    bm = bmesh.new()
    top_grid, bot_grid = [], []

    for iv in range(nv + 1):
        tv = (iv / nv) * 2.0 - 1.0  # -1..1
        trow, brow = [], []
        for iu in range(nu + 1):
            tu = (iu / nu) * 2.0 - 1.0  # -1..1
            probe = c + u_vec * (tu * half_u) + v_vec * (tv * half_v)
            ok, loc, norm, _ = host_obj.closest_point_on_mesh(probe)
            if not ok:
                loc = probe
                norm = u_vec.cross(v_vec).normalized()
            else:
                norm = norm.normalized()
            # Smooth rounded pillow bevel along the perimeter
            eu = 1.0 - max(0.0, (abs(tu) - 0.72) / 0.28) ** 2
            ev = 1.0 - max(0.0, (abs(tv) - 0.72) / 0.28) ** 2
            profile = max(0.18, math.sqrt(max(0.0, eu * ev)))
            trow.append(bm.verts.new(loc + norm * (thickness * profile)))
            brow.append(bm.verts.new(loc + norm * base_sink))
        top_grid.append(trow)
        bot_grid.append(brow)

    for iv in range(nv):
        for iu in range(nu):
            bm.faces.new((top_grid[iv][iu], top_grid[iv][iu + 1], top_grid[iv + 1][iu + 1], top_grid[iv + 1][iu]))
    for iu in range(nu):
        bm.faces.new((bot_grid[0][iu], bot_grid[0][iu + 1], top_grid[0][iu + 1], top_grid[0][iu]))
        bm.faces.new((top_grid[nv][iu], top_grid[nv][iu + 1], bot_grid[nv][iu + 1], bot_grid[nv][iu]))
    for iv in range(nv):
        bm.faces.new((bot_grid[iv][0], top_grid[iv][0], top_grid[iv + 1][0], bot_grid[iv + 1][0]))
        bm.faces.new((top_grid[iv][nu], bot_grid[iv][nu], bot_grid[iv + 1][nu], top_grid[iv + 1][nu]))

    bm.normal_update()
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    for p in mesh.polygons:
        p.use_smooth = True
    assign_box_uvs(obj, scale=5.0)
    if mat:
        mesh.materials.append(mat)
    return obj


# ---------------------------------------------------------------------------
# Build individual modular slots
# ---------------------------------------------------------------------------

def build_eyes_object(rig, tmp: Path):
    """Build two anatomically seated wet cornea eyeballs with exact iris-centered UV disks."""
    import bpy
    import bmesh
    from mathutils import Vector

    eye_a, eye_n, eye_o = generate_eye_textures(tmp)
    eye_mat = make_pbr_material(
        "mat_hero_eyes",
        eye_a,
        eye_n,
        eye_o,
        shading_model="eye",
        roughness_factor=1.0,
        metallic_factor=0.0,
        normal_scale=0.35,
        specular_tint=(1.0, 1.0, 1.0),
    )

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()

    # Exact measured eye centers on hero-street-male.glb seated snugly behind sculpted eyelids
    eye_specs = [
        ("L", Vector((0.0324, -0.0925, 1.6584)), 0.0108),
        ("R", Vector((-0.0406, -0.0910, 1.6586)), 0.0108),
    ]
    for _, center, radius in eye_specs:
        ret = bmesh.ops.create_uvsphere(bm, u_segments=28, v_segments=18, radius=radius)
        verts = ret["verts"]
        for v in verts:
            v.co += center
        for f in set(f for v in verts for f in v.link_faces):
            f.smooth = True
            for lp in f.loops:
                d = (lp.vert.co - center) / radius
                # Front of face is -Y in Blender; map anterior hemisphere cleanly to iris-centered disk
                # (u=0.5, v=0.5 at straight-ahead -Y; radius ~0.24 corresponds to ~28 deg iris aperture)
                forward = -d.y
                if forward > -0.2:
                    # Azimuthal equidistant projection centered at (0.5, 0.5)
                    u = 0.5 + d.x * 0.48
                    vv = 0.5 + d.z * 0.48
                else:
                    # Posterior sclera maps safely to outer sclera ring
                    u = 0.5 + d.x * 0.49
                    vv = 0.5 + d.z * 0.49
                lp[uv_layer].uv = (max(0.01, min(0.99, u)), max(0.01, min(0.99, vv)))

    bm.normal_update()
    mesh = bpy.data.meshes.new("HeroEyes")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("HeroEyes", mesh)
    bpy.context.scene.collection.objects.link(obj)
    mesh.materials.append(eye_mat)
    bind_rigid_to_bone(obj, rig, "head")
    add_shape_keys(obj, include_blink=False)
    return obj


def build_hair_objects(hero_obj, hair_face_mask, rig, tmp: Path):
    """Build HeroHair (swept scalp + feathered alpha-hash fringe cards) and HeroHairTucked (beanie-safe)."""
    import bpy
    import bmesh
    import numpy as np
    from mathutils import Matrix, Vector

    # 1. Base swept hair shell segmented directly from the 4K hero scan
    hair_shell = duplicate_obj(hero_obj, "HeroHairShell")
    keep_polygons_by_mask(hair_shell, hair_face_mask)
    # Keep only the hair material slot
    hair_mat = hair_shell.data.materials[2].copy()
    hair_mat.name = "mat_hero_hair_shell"
    hair_mat["cwe_shading_model"] = "hair"
    hair_mat["cwe_specular_tint"] = (0.34, 0.25, 0.19)
    hair_mat["cwe_roughness_factor"] = 0.62
    hair_shell.data.materials.clear()
    hair_shell.data.materials.append(hair_mat)
    for p in hair_shell.data.polygons:
        p.material_index = 0

    # Slightly expand hair shell by 1.2 mm along normal so it sits cleanly over recessed skull cap
    v = np.empty((len(hair_shell.data.vertices), 3), dtype=np.float32)
    n = np.empty((len(hair_shell.data.vertices), 3), dtype=np.float32)
    hair_shell.data.vertices.foreach_get("co", v.ravel())
    hair_shell.data.vertices.foreach_get("normal", n.ravel())
    v += n * 0.0012
    hair_shell.data.vertices.foreach_set("co", v.ravel())
    hair_shell.data.update()

    # 2. Feathered layered alpha-hash hair strand cards along forehead hairline, temples, & crown sweep
    hc_a, hc_n, hc_o = generate_hair_card_textures(tmp)
    card_mat = make_pbr_material(
        "mat_hero_hair_cards",
        hc_a,
        hc_n,
        hc_o,
        shading_model="hair",
        roughness_factor=0.72,
        metallic_factor=0.0,
        normal_scale=0.65,
        alpha_mode="MASK",
        double_sided=True,
        specular_tint=(0.36, 0.27, 0.20),
    )

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()

    def add_curved_card(root_pt, tangent_dir, out_dir, width, length, curl=0.012):
        segs_v = 5
        segs_u = 2
        t_dir = Vector(tangent_dir).normalized()
        o_dir = Vector(out_dir).normalized()
        side = o_dir.cross(t_dir).normalized()
        grid = []
        for iv in range(segs_v + 1):
            tv = iv / segs_v
            row = []
            w_cur = width * (1.0 - 0.35 * tv * tv)
            for iu in range(segs_u + 1):
                tu = iu / segs_u
                su = (tu - 0.5) * w_cur
                arch = (1.0 - (2.0 * tu - 1.0) ** 2) * 0.0025
                pos = (
                    Vector(root_pt)
                    + t_dir * (tv * length)
                    + o_dir * (arch + curl * math.sin(tv * math.pi) - 0.004 * tv * tv)
                    + side * su
                )
                row.append(bm.verts.new(pos))
            grid.append(row)
        for iv in range(segs_v):
            for iu in range(segs_u):
                f = bm.faces.new((grid[iv][iu], grid[iv][iu + 1], grid[iv + 1][iu + 1], grid[iv + 1][iu]))
                f.smooth = True
                uvs = [
                    (iu / segs_u, 1.0 - iv / segs_v),
                    ((iu + 1) / segs_u, 1.0 - iv / segs_v),
                    ((iu + 1) / segs_u, 1.0 - (iv + 1) / segs_v),
                    (iu / segs_u, 1.0 - (iv + 1) / segs_v),
                ]
                for lp, uv_val in zip(f.loops, uvs):
                    lp[uv_layer].uv = uv_val

    # Subtle feathered alpha-hash hair wisp cards tucked snugly along the natural hairline & temples
    for i in range(7):
        u_f = (i - 3.0) / 3.0
        x0 = u_f * 0.052
        y0 = -0.091 + 0.020 * (u_f * u_f)
        z0 = 1.738 - 0.014 * (u_f * u_f)
        add_curved_card(
            (x0, y0, z0),
            (0.45 + 0.10 * u_f, -0.18, -0.78),
            (u_f * 0.35, -0.88, 0.25),
            width=0.016,
            length=0.022,
            curl=0.002,
        )
    for side in (-1.0, 1.0):
        for j in range(3):
            z0 = 1.705 - j * 0.015
            y0 = -0.046 + j * 0.020
            x0 = side * (0.077 - j * 0.002)
            add_curved_card(
                (x0, y0, z0),
                (side * 0.05, 0.35, -0.92),
                (side * 0.94, -0.20, 0.10),
                width=0.015,
                length=0.026,
                curl=0.002,
            )

    bm.normal_update()
    cards_mesh = bpy.data.meshes.new("HeroHairCards")
    bm.to_mesh(cards_mesh)
    bm.free()
    cards_obj = bpy.data.objects.new("HeroHairCards", cards_mesh)
    bpy.context.scene.collection.objects.link(cards_obj)
    cards_mesh.materials.append(card_mat)

    hair_full = join_objects([hair_shell, cards_obj], "HeroHair")
    bind_rigid_to_bone(hair_full, rig, "head")
    add_shape_keys(hair_full, include_blink=False)

    # 3. Tucked hair variant for Alpine knit beanie (clips cleanly below beanie cuff plane)
    hair_tucked = duplicate_obj(hero_obj, "HeroHairTucked")
    xyz_faces = np.array([list(p.center) for p in hair_tucked.data.polygons], dtype=np.float32)
    # Keep hair below beanie cuff line (z < 1.705 in front, sloping down to 1.665 in back)
    cuff_z = 1.698 - 0.14 * np.clip(xyz_faces[:, 1] + 0.08, 0.0, 0.18)
    tucked_mask = hair_face_mask & (xyz_faces[:, 2] < cuff_z)
    keep_polygons_by_mask(hair_tucked, tucked_mask)
    hair_tucked.data.materials.clear()
    hair_tucked.data.materials.append(hair_mat.copy())
    for p in hair_tucked.data.polygons:
        p.material_index = 0
    bind_rigid_to_bone(hair_tucked, rig, "head")
    add_shape_keys(hair_tucked, include_blink=False)

    return hair_full, hair_tucked


def build_alpine_headgear(hero_obj, rig, tmp: Path):
    """Build ribbed knit wool expedition beanie + raised reflective glacier goggles on brow."""
    import bpy
    import bmesh
    import numpy as np
    from mathutils import Vector

    knit_a, knit_n, knit_o = generate_fabric_textures(
        "alpine_beanie_knit",
        (0.11, 0.125, 0.145),
        (0.06, 0.07, 0.085),
        rough_base=0.88,
        metallic_base=0.0,
        pattern="knit",
        tmp=tmp,
        size=512,
    )
    beanie_mat = make_pbr_material("mat_alpine_beanie", knit_a, knit_n, knit_o, normal_scale=0.95)

    frame_a, frame_n, frame_o = generate_fabric_textures(
        "alpine_goggle_frame",
        (0.08, 0.09, 0.10),
        (0.18, 0.19, 0.21),
        rough_base=0.42,
        metallic_base=0.05,
        pattern="ripstop",
        tmp=tmp,
        size=256,
    )
    frame_mat = make_pbr_material("mat_alpine_goggle_frame", frame_a, frame_n, frame_o, normal_scale=0.35)

    # Reflective amber-gold iridium ski goggle visor
    lens_mat = bpy.data.materials.new("mat_alpine_goggle_lens")
    lens_mat.use_nodes = True
    bsdf = lens_mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.78, 0.36, 0.08, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.65
    bsdf.inputs["Roughness"].default_value = 0.08

    # Measure skull bounds from hero head vertices
    v = np.empty((len(hero_obj.data.vertices), 3), dtype=np.float32)
    hero_obj.data.vertices.foreach_get("co", v.ravel())
    skull = v[v[:, 2] > 1.66]
    cx = float(0.5 * (skull[:, 0].min() + skull[:, 0].max()))
    cy = float(0.5 * (skull[:, 1].min() + skull[:, 1].max()))
    rx = float(0.5 * (skull[:, 0].max() - skull[:, 0].min())) + 0.0085
    ry = float(0.5 * (skull[:, 1].max() - skull[:, 1].min())) + 0.0095
    z_top = float(skull[:, 2].max()) + 0.015

    # 1. Ribbed knit beanie dome + folded thick cuff
    bm = bmesh.new()
    segs = 36
    rings = 14
    ring_verts = []
    for ir in range(rings):
        t = ir / (rings - 1)  # 0=bottom cuff, 1=top apex
        phi = t * (0.48 * math.pi)
        cp = math.cos(phi)
        sp = math.sin(phi)
        # Folded ribbed cuff flare on bottom 3 rings
        cuff_flare = 0.0065 * math.sin(min(1.0, t / 0.26) * math.pi) if t < 0.26 else 0.0
        row = []
        for iseg in range(segs):
            a = iseg * (2.0 * math.pi / segs)
            ca, sa = math.cos(a), math.sin(a)
            rib = 0.0014 * math.sin(a * 24.0) * (1.0 - t * 0.7)
            x = cx + (rx * cp + cuff_flare + rib) * ca
            y = cy + (ry * cp + cuff_flare + rib) * sa
            # Front edge sits above brows (z~1.698), back edge covers occipital skull (z~1.652)
            base_z = 1.676 - 0.024 * sa
            z = base_z + (z_top - base_z) * (sp ** 0.85)
            row.append(bm.verts.new((x, y, z)))
        ring_verts.append(row)

    apex = bm.verts.new((cx, cy + 0.006, z_top + 0.004))
    for ir in range(rings - 1):
        for iseg in range(segs):
            j = (iseg + 1) % segs
            bm.faces.new((ring_verts[ir][iseg], ring_verts[ir][j], ring_verts[ir + 1][j], ring_verts[ir + 1][iseg]))
    for iseg in range(segs):
        j = (iseg + 1) % segs
        bm.faces.new((ring_verts[-1][iseg], ring_verts[-1][j], apex))
    # Close inner cuff rim cleanly
    inner_row = [bm.verts.new((cx + (rx - 0.008) * math.cos(i * 2.0 * math.pi / segs),
                               cy + (ry - 0.008) * math.sin(i * 2.0 * math.pi / segs),
                               1.682 - 0.022 * math.sin(i * 2.0 * math.pi / segs))) for i in range(segs)]
    for iseg in range(segs):
        j = (iseg + 1) % segs
        bm.faces.new((inner_row[iseg], inner_row[j], ring_verts[0][j], ring_verts[0][iseg]))

    bm.normal_update()
    beanie_mesh = bpy.data.meshes.new("AlpineBeanie")
    bm.to_mesh(beanie_mesh)
    bm.free()
    beanie_obj = bpy.data.objects.new("AlpineBeanie", beanie_mesh)
    bpy.context.scene.collection.objects.link(beanie_obj)
    for p in beanie_mesh.polygons:
        p.use_smooth = True
    assign_box_uvs(beanie_obj, scale=5.0)
    beanie_mesh.materials.append(beanie_mat)

    # 2. Sleek curved glacier goggles resting on the beanie brow + elastic wrap strap
    def build_curved_shield(name, z_mid, half_h, r_off, thick, span_deg, mat):
        bm2 = bmesh.new()
        nu, nv = 22, 6
        f_grid, b_grid = [], []
        for iv in range(nv + 1):
            tv = (iv / nv) * 2.0 - 1.0  # -1..1
            fr, br = [], []
            for iu in range(nu + 1):
                tu = (iu / nu) * 2.0 - 1.0  # -1..1
                ang = -math.pi * 0.5 + math.radians(span_deg) * tu
                ca, sa = math.cos(ang), math.sin(ang)
                # Subtle nose-bridge cutout along bottom center
                cut = 0.009 * math.exp(-(tu / 0.22) ** 2) if tv < 0.0 else 0.0
                z_cur = z_mid + tv * half_h * (1.0 - 0.12 * tu * tu) + cut * (-tv)
                rf = 1.0 + r_off + thick * (1.0 - 0.15 * tv * tv)
                rb = 1.0 + r_off
                fr.append(bm2.verts.new((cx + rx * rf * ca, cy + ry * rf * sa, z_cur)))
                br.append(bm2.verts.new((cx + rx * rb * ca, cy + ry * rb * sa, z_cur)))
            f_grid.append(fr)
            b_grid.append(br)
        for iv in range(nv):
            for iu in range(nu):
                bm2.faces.new((f_grid[iv][iu], f_grid[iv][iu + 1], f_grid[iv + 1][iu + 1], f_grid[iv + 1][iu]))
                bm2.faces.new((b_grid[iv][iu + 1], b_grid[iv][iu], b_grid[iv + 1][iu], b_grid[iv + 1][iu + 1]))
        # Stitch edges
        for iu in range(nu):
            bm2.faces.new((b_grid[0][iu], b_grid[0][iu + 1], f_grid[0][iu + 1], f_grid[0][iu]))
            bm2.faces.new((f_grid[nv][iu], f_grid[nv][iu + 1], b_grid[nv][iu + 1], b_grid[nv][iu]))
        for iv in range(nv):
            bm2.faces.new((b_grid[iv][0], f_grid[iv][0], f_grid[iv + 1][0], b_grid[iv + 1][0]))
            bm2.faces.new((f_grid[iv][nu], b_grid[iv][nu], b_grid[iv + 1][nu], f_grid[iv + 1][nu]))
        bm2.normal_update()
        me = bpy.data.meshes.new(name)
        bm2.to_mesh(me)
        bm2.free()
        o = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(o)
        for p in me.polygons:
            p.use_smooth = True
        assign_box_uvs(o, scale=6.0)
        me.materials.append(mat)
        return o

    goggle_frame = build_curved_shield("GoggleFrame", 1.724, 0.025, 0.05, 0.14, 52.0, frame_mat)
    goggle_lens = build_curved_shield("GoggleLens", 1.724, 0.020, 0.14, 0.09, 46.0, lens_mat)
    goggle_strap = build_ring_collar_or_belt("GoggleStrap", 1.702, 1.730, v, radial_offset=0.011, thickness=0.005, mat=frame_mat, segs=36)

    headgear = join_objects([beanie_obj, goggle_frame, goggle_lens, goggle_strap], "AlpineHeadgear")
    bind_rigid_to_bone(headgear, rig, "head")
    add_shape_keys(headgear, include_blink=False)
    return headgear


def build_survey_outfit(street_top, street_bot, street_foot, hero_obj, rig, tmp: Path):
    """Build Field Survey Gear: tactical expedition jacket, cargo trousers + utility belt, rugged field boots."""
    import bpy
    import numpy as np

    hero_v = np.empty((len(hero_obj.data.vertices), 3), dtype=np.float32)
    hero_obj.data.vertices.foreach_get("co", hero_v.ravel())

    # Paint crisp anti-aliased Cordura shoulder/elbow panels directly into UV atlas (zero polygon sawtooth!)
    def paint_survey_top(xyz_map, fold, rgb, orm):
        ax = np.abs(xyz_map[..., 0])
        yy = xyz_map[..., 1]
        zz = xyz_map[..., 2]
        yoke = smoothstep(1.395, 1.412, zz) * smoothstep(0.075, 0.095, ax)
        elbow = smoothstep(1.11, 1.13, zz) * (1.0 - smoothstep(1.23, 1.25, zz)) * smoothstep(0.24, 0.27, ax) * smoothstep(-0.02, 0.01, yy)
        # Subtle inner dark crew undershirt visible at open front chest collar
        tee = smoothstep(1.30, 1.35, zz) * (1.0 - smoothstep(0.045, 0.068, ax)) * smoothstep(-0.08, -0.11, yy)
        panel = np.clip(np.maximum(yoke, elbow), 0.0, 1.0)
        cordura_col = np.array([0.13, 0.145, 0.15], dtype=np.float32) * (0.65 + 0.45 * fold[..., None])
        tee_col = np.array([0.16, 0.17, 0.175], dtype=np.float32) * (0.72 + 0.35 * fold[..., None])
        rgb[:] = rgb * (1.0 - panel[..., None]) + cordura_col * panel[..., None]
        rgb[:] = rgb * (1.0 - tee[..., None]) + tee_col * tee[..., None]
        orm[..., 1] = orm[..., 1] * (1.0 - panel) + 0.64 * panel

    olive_a, olive_n, olive_o = recolor_tripo_textures(
        street_top, "survey_jacket_olive", (0.28, 0.33, 0.21), (0.16, 0.19, 0.12), 0.74, 0.90, "canvas", tmp,
        zone_painter=paint_survey_top,
    )
    jacket_mat = make_pbr_material("mat_survey_jacket", olive_a, olive_n, olive_o, normal_scale=0.80)

    yoke_a, yoke_n, yoke_o = generate_fabric_textures(
        "survey_cordura", (0.14, 0.15, 0.16), (0.09, 0.10, 0.11), 0.62, 0.0, "canvas", tmp, size=512
    )
    cordura_mat = make_pbr_material("mat_survey_cordura", yoke_a, yoke_n, yoke_o, normal_scale=0.90)

    pocket_a, pocket_n, pocket_o = generate_fabric_textures(
        "survey_canvas_pocket", (0.25, 0.31, 0.20), (0.16, 0.20, 0.13), 0.78, 0.0, "canvas", tmp, size=512
    )
    pocket_mat = make_pbr_material("mat_survey_pocket", pocket_a, pocket_n, pocket_o, normal_scale=0.85)

    strap_a, strap_n, strap_o = generate_fabric_textures(
        "survey_webbing", (0.44, 0.35, 0.22), (0.28, 0.22, 0.14), 0.74, 0.0, "canvas", tmp, size=512
    )
    strap_mat = make_pbr_material("mat_survey_strap", strap_a, strap_n, strap_o, normal_scale=0.80)

    brass_a, brass_n, brass_o = generate_fabric_textures(
        "survey_brass", (0.64, 0.50, 0.24), (0.38, 0.30, 0.15), 0.30, 0.88, "metal", tmp, size=256
    )
    brass_mat = make_pbr_material("mat_survey_brass", brass_a, brass_n, brass_o, normal_scale=0.35)

    khaki_a, khaki_n, khaki_o = recolor_tripo_textures(
        street_bot, "survey_cargo_khaki", (0.42, 0.38, 0.29), (0.24, 0.21, 0.16), 0.76, 0.92, "ripstop", tmp
    )
    cargo_mat = make_pbr_material("mat_survey_cargo", khaki_a, khaki_n, khaki_o, normal_scale=0.85)

    cargo_pkt_a, cargo_pkt_n, cargo_pkt_o = generate_fabric_textures(
        "survey_cargo_pkt", (0.38, 0.34, 0.26), (0.24, 0.21, 0.15), 0.80, 0.0, "ripstop", tmp, size=512
    )
    cargo_pkt_mat = make_pbr_material("mat_survey_cargo_pkt", cargo_pkt_a, cargo_pkt_n, cargo_pkt_o, normal_scale=0.85)

    leather_a, leather_n, leather_o = generate_fabric_textures(
        "survey_leather", (0.24, 0.14, 0.08), (0.14, 0.08, 0.045), 0.50, 0.0, "leather", tmp, size=512
    )
    leather_mat = make_pbr_material("mat_survey_leather", leather_a, leather_n, leather_o, normal_scale=0.90)

    boot_a, boot_n, boot_o = recolor_tripo_textures(
        street_foot, "survey_boot_leather", (0.26, 0.15, 0.085), (0.11, 0.08, 0.06), 0.48, 0.78, "leather", tmp
    )
    boot_mat = make_pbr_material("mat_survey_boot", boot_a, boot_n, boot_o, normal_scale=0.90)

    # --- 1. Survey Top: Tactical Expedition Field Jacket ---
    top_base = duplicate_obj(street_top, "SurveyTopBase")
    # Reshape silhouette: slightly boxy structured field-jacket hem + stand-up collar
    v = np.empty((len(top_base.data.vertices), 3), dtype=np.float32)
    n = np.empty((len(top_base.data.vertices), 3), dtype=np.float32)
    top_base.data.vertices.foreach_get("co", v.ravel())
    top_base.data.vertices.foreach_get("normal", n.ravel())
    # Slight structured expedition bulk (4mm outward), hem meets utility belt cleanly
    hem_drop = smoothstep(0.98, 0.89, v[:, 2]) * (1.0 - smoothstep(0.24, 0.32, np.abs(v[:, 0])))
    v[:, 2] -= 0.008 * hem_drop
    v += n * (0.0040 + 0.002 * hem_drop)[:, None]
    top_base.data.vertices.foreach_set("co", v.ravel())
    top_base.data.update()
    # Keep single crisp UV-baked jacket material on base mesh (zero jagged material seams!)
    top_base.data.materials.clear()
    top_base.data.materials.append(jacket_mat)
    top_base.data.polygons.foreach_set("material_index", np.zeros(len(top_base.data.polygons), dtype=np.int32))

    # Sculpted contoured 3D expedition details on jacket (hugging the curved torso cleanly!)
    top_parts = [top_base]
    # Tailored stand-up storm collar hugging strictly around the neck (max_abs_x=0.094)
    top_parts.append(build_ring_collar_or_belt("SurveyCollar", 1.468, 1.520, hero_v, radial_offset=0.011, thickness=0.007, mat=cordura_mat, segs=32, max_abs_x=0.094))
    # Contoured bellows chest pockets + flaps + brass snaps + hip pockets + shoulder epaulettes
    for side in (-1.0, 1.0):
        px = side * 0.092
        top_parts.append(add_conforming_patch(f"ChestPocket_{side}", top_base, (px, -0.145, 1.285), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.044, 0.052, 0.012, pocket_mat))
        top_parts.append(add_conforming_patch(f"ChestFlap_{side}", top_base, (px, -0.150, 1.326), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.046, 0.017, 0.016, cordura_mat))
        top_parts.append(add_cylinder_part(f"ChestSnap_{side}", (px, -0.154, 1.318), 0.0055, 0.008, (math.pi * 0.5, 0.0, 0.0), 12, brass_mat))
        top_parts.append(add_conforming_patch(f"HipPocket_{side}", top_base, (side * 0.118, -0.135, 1.005), (0.95, side * 0.30, 0.0), (0.0, 0.0, 1.0), 0.048, 0.056, 0.013, pocket_mat))
        top_parts.append(add_conforming_patch(f"HipFlap_{side}", top_base, (side * 0.120, -0.140, 1.050), (0.95, side * 0.30, 0.0), (0.0, 0.0, 1.0), 0.050, 0.016, 0.017, cordura_mat))
        top_parts.append(add_conforming_patch(f"Epaulette_{side}", top_base, (side * 0.148, 0.005, 1.462), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.042, 0.016, 0.007, strap_mat, nu=5, nv=4))
    # Compact chest field radio transceiver on left upper chest + front storm placket
    top_parts.append(add_conforming_patch("FieldRadio", top_base, (0.098, -0.145, 1.375), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.020, 0.036, 0.020, cordura_mat, nu=5, nv=5))
    top_parts.append(add_cylinder_part("RadioAntenna", (0.110, -0.144, 1.445), 0.0028, 0.080, (0.08, -0.10, 0.0), 10, brass_mat))
    top_parts.append(add_conforming_patch("FrontPlacket", top_base, (0.0, -0.146, 1.180), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.016, 0.255, 0.008, cordura_mat, nu=4, nv=10))

    survey_top = join_objects(top_parts, "SurveyTop")
    copy_weights_from_donor(survey_top, hero_obj, rig, smooth_iters=2)
    add_shape_keys(survey_top, include_blink=False)

    # --- 2. Survey Bottom: Cargo Trousers + Utility Belt + Field Pouches ---
    bot_base = duplicate_obj(street_bot, "SurveyBotBase")
    v = np.empty((len(bot_base.data.vertices), 3), dtype=np.float32)
    n = np.empty((len(bot_base.data.vertices), 3), dtype=np.float32)
    bot_base.data.vertices.foreach_get("co", v.ravel())
    bot_base.data.vertices.foreach_get("normal", n.ravel())
    v += n * 0.0035
    bot_base.data.vertices.foreach_set("co", v.ravel())
    bot_base.data.update()
    # Keep clean single UV-baked khaki cargo material (sculpted 3D knee pads provide dark Cordura reinforcement!)
    bot_base.data.materials.clear()
    bot_base.data.materials.append(cargo_mat)
    bot_base.data.polygons.foreach_set("material_index", np.zeros(len(bot_base.data.polygons), dtype=np.int32))

    bot_parts = [bot_base]
    # Form-fitting leather utility belt at waist + brass buckle + contoured hip pouches
    bot_parts.append(build_ring_collar_or_belt("SurveyBelt", 0.892, 0.934, hero_v, radial_offset=0.011, thickness=0.008, mat=leather_mat, segs=40, max_abs_x=0.22))
    bot_parts.append(add_conforming_patch("BeltBuckle", bot_base, (0.0, -0.148, 0.902), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.028, 0.024, 0.015, brass_mat, nu=5, nv=5))
    bot_parts.append(add_conforming_patch("RightHipPouch", bot_base, (-0.188, -0.020, 0.875), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 0.042, 0.048, 0.022, leather_mat, nu=5, nv=5))
    bot_parts.append(add_conforming_patch("LeftSampleCase", bot_base, (0.188, -0.010, 0.875), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 0.040, 0.050, 0.022, leather_mat, nu=5, nv=5))
    # Contoured thigh cargo pockets + flaps + sculpted curved knee pads
    for side in (-1.0, 1.0):
        bot_parts.append(add_conforming_patch(f"CargoPkt_{side}", bot_base, (side * 0.200, 0.008, 0.650), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 0.056, 0.076, 0.014, cargo_pkt_mat))
        bot_parts.append(add_conforming_patch(f"CargoFlap_{side}", bot_base, (side * 0.204, 0.008, 0.714), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 0.058, 0.018, 0.018, cordura_mat))
        bot_parts.append(add_conforming_patch(f"KneePad_{side}", bot_base, (side * 0.114, -0.068, 0.486), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.048, 0.056, 0.011, cordura_mat))

    survey_bot = join_objects(bot_parts, "SurveyBottom")
    copy_weights_from_donor(survey_bot, hero_obj, rig, smooth_iters=2)
    add_shape_keys(survey_bot, include_blink=False)

    # --- 3. Survey Footwear: Rugged High-Ankle Leather Field Boots ---
    foot_base = duplicate_obj(street_foot, "SurveyFootBase")
    v = np.empty((len(foot_base.data.vertices), 3), dtype=np.float32)
    n = np.empty((len(foot_base.data.vertices), 3), dtype=np.float32)
    foot_base.data.vertices.foreach_get("co", v.ravel())
    foot_base.data.vertices.foreach_get("normal", n.ravel())
    # Chunkier rugged boot toe & collar, keep sole grounded at z=0
    sole_w = smoothstep(0.015, 0.05, v[:, 2])
    v[:, 0] += n[:, 0] * 0.007 * sole_w
    v[:, 1] += n[:, 1] * 0.007 * sole_w
    # Extend upper boot collar cleanly up to z=0.145
    collar_lift = smoothstep(0.075, 0.105, v[:, 2])
    v[:, 2] += 0.048 * collar_lift
    foot_base.data.vertices.foreach_set("co", v.ravel())
    foot_base.data.update()
    foot_base.data.materials.clear()
    foot_base.data.materials.append(boot_mat)
    foot_base.data.materials.append(cordura_mat)
    f_centers = np.array([list(p.center) for p in foot_base.data.polygons], dtype=np.float32)
    sole_mask = f_centers[:, 2] < 0.034
    foot_base.data.polygons.foreach_set("material_index", np.where(sole_mask, 1, 0).astype(np.int32))

    # Add sculpted padded ankle collar + lugged heel block on each boot
    foot_parts = [foot_base]
    for side in (-1.0, 1.0):
        foot_parts.append(add_cylinder_part(f"BootCollar_{side}", (side * 0.135, 0.060, 0.142), 0.062, 0.036, (0.0, 0.0, 0.0), 20, leather_mat))
    survey_foot = join_objects(foot_parts, "SurveyFootwear")
    copy_weights_from_donor(survey_foot, hero_obj, rig, smooth_iters=1)
    add_shape_keys(survey_foot, include_blink=False)

    return survey_top, survey_bot, survey_foot


def build_alpine_outfit(street_top, street_bot, street_foot, hero_obj, rig, tmp: Path):
    """Build Alpine Expedition: insulated baffled rescue parka, storm trousers, alpine boots, beanie+goggles."""
    import bpy
    import bmesh
    import numpy as np
    from mathutils import Vector

    hero_v = np.empty((len(hero_obj.data.vertices), 3), dtype=np.float32)
    hero_obj.data.vertices.foreach_get("co", hero_v.ravel())

    # Paint razor-sharp anti-aliased Gore-Tex shoulder/cuff yokes & reflective silver bands into UV atlas!
    def paint_alpine_parka(xyz_map, fold, rgb, orm):
        ax = np.abs(xyz_map[..., 0])
        zz = xyz_map[..., 2]
        yoke_top = smoothstep(1.375, 1.388, zz)
        yoke_cuff = smoothstep(0.295, 0.312, ax) * (1.0 - smoothstep(1.115, 1.132, zz))
        yoke_hem = 1.0 - smoothstep(0.875, 0.892, zz)
        yoke = np.clip(np.maximum(yoke_top, np.maximum(yoke_cuff, yoke_hem)), 0.0, 1.0)
        refl_chest = smoothstep(1.350, 1.356, zz) * (1.0 - smoothstep(1.374, 1.380, zz)) * (1.0 - smoothstep(0.24, 0.27, ax))
        refl_arm = smoothstep(1.118, 1.124, zz) * (1.0 - smoothstep(1.142, 1.148, zz)) * smoothstep(0.26, 0.285, ax)
        refl = np.clip(np.maximum(refl_chest, refl_arm), 0.0, 1.0)
        # Horizontal subtle baffle stitch shading lines every 10.5cm
        baffle_seam = np.exp(-((np.abs(((zz - 0.82) / 0.105) % 1.0 - 0.5) - 0.5) / 0.055) ** 2) * (1.0 - yoke) * (1.0 - refl)
        rgb[:] *= (1.0 - 0.24 * baffle_seam[..., None])
        obsidian = np.array([0.095, 0.108, 0.125], dtype=np.float32) * (0.68 + 0.42 * fold[..., None])
        silver = np.array([0.74, 0.78, 0.82], dtype=np.float32) * (0.85 + 0.20 * fold[..., None])
        rgb[:] = rgb * (1.0 - yoke[..., None]) + obsidian * yoke[..., None]
        rgb[:] = rgb * (1.0 - refl[..., None]) + silver * refl[..., None]
        orm[..., 1] = orm[..., 1] * (1.0 - yoke) + 0.56 * yoke
        orm[..., 1] = orm[..., 1] * (1.0 - refl) + 0.24 * refl
        orm[..., 2] = orm[..., 2] * (1.0 - refl) + 0.35 * refl

    # Rescue vermilion-orange technical DWR ripstop shell with crisp baked yokes & reflective stripes
    parka_a, parka_n, parka_o = recolor_tripo_textures(
        street_top, "alpine_parka_orange", (0.76, 0.18, 0.06), (0.42, 0.09, 0.03), 0.44, 0.62, "ripstop", tmp,
        zone_painter=paint_alpine_parka,
    )
    parka_mat = make_pbr_material("mat_alpine_parka", parka_a, parka_n, parka_o, normal_scale=0.72)

    def paint_alpine_pants(xyz_map, fold, rgb, orm):
        ax = np.abs(xyz_map[..., 0])
        yy = xyz_map[..., 1]
        zz = xyz_map[..., 2]
        kick = (1.0 - smoothstep(0.28, 0.31, zz)) * (1.0 - smoothstep(0.115, 0.132, ax))
        # Sleek narrow orange waterproof side vent zip stripe (8mm wide!)
        side_zip = smoothstep(0.56, 0.57, zz) * (1.0 - smoothstep(0.76, 0.77, zz)) * smoothstep(0.182, 0.192, ax) * (1.0 - smoothstep(0.012, 0.020, np.abs(yy)))
        kick_col = np.array([0.055, 0.062, 0.072], dtype=np.float32) * (0.7 + 0.35 * fold[..., None])
        zip_col = np.array([0.82, 0.24, 0.06], dtype=np.float32)
        rgb[:] = rgb * (1.0 - kick[..., None]) + kick_col * kick[..., None]
        rgb[:] = rgb * (1.0 - side_zip[..., None]) + zip_col * side_zip[..., None]
        orm[..., 1] = orm[..., 1] * (1.0 - kick) + 0.48 * kick

    # Matte obsidian-charcoal Gore-Tex abrasion panels
    shell_a, shell_n, shell_o = generate_fabric_textures(
        "alpine_goretex_black", (0.09, 0.105, 0.125), (0.045, 0.055, 0.068), 0.52, 0.0, "ripstop", tmp, size=512
    )
    shell_mat = make_pbr_material("mat_alpine_shell", shell_a, shell_n, shell_o, normal_scale=0.75)

    # Reflective silver-grey expedition safety tape
    refl_a, refl_n, refl_o = generate_fabric_textures(
        "alpine_reflective", (0.76, 0.80, 0.84), (0.58, 0.62, 0.68), 0.24, 0.40, "metal", tmp, size=256
    )
    refl_mat = make_pbr_material("mat_alpine_reflective", refl_a, refl_n, refl_o, normal_scale=0.25)

    # Mottled wolf-grey faux-fur storm hood ruff
    fur_a, fur_n, fur_o = generate_fabric_textures(
        "alpine_hood_fur", (0.42, 0.39, 0.35), (0.16, 0.14, 0.12), 0.88, 0.0, "fur", tmp, size=512
    )
    fur_mat = make_pbr_material("mat_alpine_fur", fur_a, fur_n, fur_o, normal_scale=1.0)

    # Deep alpine slate-navy waterproof storm trousers with UV-baked crampon kick-patches & sleek orange side zips
    pants_a, pants_n, pants_o = recolor_tripo_textures(
        street_bot, "alpine_storm_pants", (0.11, 0.13, 0.165), (0.05, 0.06, 0.085), 0.48, 0.68, "ripstop", tmp,
        zone_painter=paint_alpine_pants,
    )
    pants_mat = make_pbr_material("mat_alpine_pants", pants_a, pants_n, pants_o, normal_scale=0.72)

    # Insulated alpine mountaineering boot shell
    aboot_a, aboot_n, aboot_o = recolor_tripo_textures(
        street_foot, "alpine_boot_shell", (0.10, 0.11, 0.13), (0.05, 0.055, 0.065), 0.40, 0.62, "ripstop", tmp
    )
    aboot_mat = make_pbr_material("mat_alpine_boot", aboot_a, aboot_n, aboot_o, normal_scale=0.85)

    orange_acc_a, orange_acc_n, orange_acc_o = generate_fabric_textures(
        "alpine_orange_trim", (0.82, 0.24, 0.06), (0.55, 0.14, 0.03), 0.42, 0.05, "ripstop", tmp, size=256
    )
    orange_trim_mat = make_pbr_material("mat_alpine_orange_trim", orange_acc_a, orange_acc_n, orange_acc_o, normal_scale=0.45)

    # --- 1. Alpine Top: Insulated Baffled Technical Parka + Fur-Trimmed Storm Hood ---
    parka_base = duplicate_obj(street_top, "AlpineParkaBase")
    v = np.empty((len(parka_base.data.vertices), 3), dtype=np.float32)
    n = np.empty((len(parka_base.data.vertices), 3), dtype=np.float32)
    parka_base.data.vertices.foreach_get("co", v.ravel())
    parka_base.data.vertices.foreach_get("normal", n.ravel())

    # Smooth rounded horizontal down-baffle quilting + insulated loft + extended mid-thigh parka hem
    hem_drop = smoothstep(1.02, 0.89, v[:, 2]) * (1.0 - smoothstep(0.24, 0.34, np.abs(v[:, 0])))
    v[:, 2] -= 0.095 * hem_drop
    # Smooth C2 cosine quilted down chambers every 10.5 cm (zero spiky crease artifacts!)
    baffle_phase = (v[:, 2] - 0.82) / 0.105
    baffle_loft = 0.5 - 0.5 * np.cos(2.0 * math.pi * baffle_phase)
    cuff_taper = 1.0 - 0.72 * smoothstep(0.35, 0.44, np.abs(v[:, 0]))
    collar_taper = 1.0 - 0.80 * smoothstep(1.42, 1.50, v[:, 2])
    loft_mm = (0.009 + 0.010 * baffle_loft) * cuff_taper * collar_taper
    v += n * loft_mm[:, None]
    parka_base.data.vertices.foreach_set("co", v.ravel())
    parka_base.data.update()
    # Recompute clean smooth normals across the quilted chambers
    bm_tmp = bmesh.new()
    bm_tmp.from_mesh(parka_base.data)
    bm_tmp.normal_update()
    bm_tmp.to_mesh(parka_base.data)
    bm_tmp.free()
    parka_base.data.update()

    # Single UV-baked rescue-orange + obsidian Gore-Tex + reflective silver material (razor-sharp seams!)
    parka_base.data.materials.clear()
    parka_base.data.materials.append(parka_mat)
    parka_base.data.polygons.foreach_set("material_index", np.zeros(len(parka_base.data.polygons), dtype=np.int32))

    parka_parts = [parka_base]
    # Tailored insulated storm chin-guard collar hugging strictly around the neck (max_abs_x=0.100)
    parka_parts.append(build_ring_collar_or_belt("AlpineStormCollar", 1.465, 1.535, hero_v, radial_offset=0.013, thickness=0.011, mat=shell_mat, segs=36, max_abs_x=0.100))
    # Compact draped insulated storm hood tucked neatly behind neck + sculpted fur ruff rim
    bm_hood = bmesh.new()
    segs_h = 26
    rings_h = 7
    h_grid = []
    for ir in range(rings_h):
        t = ir / (rings_h - 1)
        row = []
        for iseg in range(segs_h):
            ang = math.radians(-10.0 + 200.0 * (iseg / (segs_h - 1)))
            ca, sa = math.cos(ang), math.sin(ang)
            r_lat = 0.098 + 0.018 * math.sin(t * math.pi)
            r_back = 0.075 + 0.085 * t
            z_cur = 1.535 - 0.115 * (t ** 1.15) - 0.018 * (1.0 - max(0.0, sa))
            x = r_lat * ca * (1.0 - 0.15 * t)
            y = 0.02 + r_back * max(-0.08, sa)
            row.append(bm_hood.verts.new((x, y, z_cur)))
        h_grid.append(row)
    for ir in range(rings_h - 1):
        for iseg in range(segs_h - 1):
            f = bm_hood.faces.new((h_grid[ir][iseg], h_grid[ir][iseg + 1], h_grid[ir + 1][iseg + 1], h_grid[ir + 1][iseg]))
            f.smooth = True
    bm_hood.normal_update()
    hood_mesh = bpy.data.meshes.new("AlpineStormHood")
    bm_hood.to_mesh(hood_mesh)
    bm_hood.free()
    hood_obj = bpy.data.objects.new("AlpineStormHood", hood_mesh)
    bpy.context.scene.collection.objects.link(hood_obj)
    assign_box_uvs(hood_obj, scale=4.0)
    hood_mesh.materials.append(parka_mat)
    sol = hood_obj.modifiers.new("Solid", "SOLIDIFY")
    sol.thickness = 0.016
    from retarget_human_asset import activate
    activate(hood_obj)
    bpy.ops.object.modifier_apply(modifier=sol.name)
    parka_parts.append(hood_obj)

    # Plush wolf-grey fur trim along front rim of draped storm hood
    bm_fur = bmesh.new()
    segs_f = 24
    tube_s = 10
    f_rings = []
    for i in range(segs_f):
        ang = math.radians(-10.0 + 200.0 * (i / (segs_f - 1)))
        ca, sa = math.cos(ang), math.sin(ang)
        center = Vector((0.104 * ca, 0.022 + 0.085 * max(-0.08, sa), 1.534 - 0.016 * (1.0 - max(0.0, sa))))
        radial = Vector((ca, sa, 0.25)).normalized()
        tang = Vector((-sa, ca, 0.0)).normalized()
        upv = tang.cross(radial).normalized()
        rr = []
        for k in range(tube_s):
            a2 = k * (2.0 * math.pi / tube_s)
            rad = 0.017 * (0.85 + 0.22 * math.sin(i * 3.7 + k * 2.1))
            rr.append(bm_fur.verts.new(center + (radial * math.cos(a2) + upv * math.sin(a2)) * rad))
        f_rings.append(rr)
    for i in range(segs_f - 1):
        for k in range(tube_s):
            kn = (k + 1) % tube_s
            f = bm_fur.faces.new((f_rings[i][k], f_rings[i][kn], f_rings[i + 1][kn], f_rings[i + 1][k]))
            f.smooth = True
    bm_fur.normal_update()
    fur_mesh = bpy.data.meshes.new("AlpineHoodFur")
    bm_fur.to_mesh(fur_mesh)
    bm_fur.free()
    fur_obj = bpy.data.objects.new("AlpineHoodFur", fur_mesh)
    bpy.context.scene.collection.objects.link(fur_obj)
    assign_box_uvs(fur_obj, scale=6.0)
    fur_mesh.materials.append(fur_mat)
    parka_parts.append(fur_obj)

    # Contoured front storm placket & avalanche beacon chest pocket
    parka_parts.append(add_conforming_patch("AlpinePlacket", parka_base, (0.0, -0.162, 1.155), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.020, 0.295, 0.010, shell_mat, nu=4, nv=10))
    parka_parts.append(add_conforming_patch("BeaconPocket", parka_base, (0.098, -0.162, 1.290), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.042, 0.054, 0.012, shell_mat))
    parka_parts.append(add_conforming_patch("BeaconZip", parka_base, (0.098, -0.172, 1.330), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.036, 0.007, 0.015, refl_mat, nu=5, nv=3))

    alpine_top = join_objects(parka_parts, "AlpineTop")
    copy_weights_from_donor(alpine_top, hero_obj, rig, smooth_iters=2)
    add_shape_keys(alpine_top, include_blink=False)

    # --- 2. Alpine Bottom: Insulated Storm Trousers + Snow Gaiters ---
    bot_base = duplicate_obj(street_bot, "AlpineBotBase")
    v = np.empty((len(bot_base.data.vertices), 3), dtype=np.float32)
    n = np.empty((len(bot_base.data.vertices), 3), dtype=np.float32)
    bot_base.data.vertices.foreach_get("co", v.ravel())
    bot_base.data.vertices.foreach_get("normal", n.ravel())
    # Bulkier insulated storm hardshell cut + flared snow gaiter cuff at ankles
    gaiter_flare = smoothstep(0.26, 0.11, v[:, 2]) * 0.012
    v += n * (0.010 + gaiter_flare[:, None])
    bot_base.data.vertices.foreach_set("co", v.ravel())
    bot_base.data.update()
    # Single UV-baked storm trouser material (razor-sharp kick-patch & narrow orange zip seams!)
    bot_base.data.materials.clear()
    bot_base.data.materials.append(pants_mat)
    bot_base.data.polygons.foreach_set("material_index", np.zeros(len(bot_base.data.polygons), dtype=np.int32))
    copy_weights_from_donor(bot_base, hero_obj, rig, smooth_iters=2)
    add_shape_keys(bot_base, include_blink=False)

    # --- 3. Alpine Footwear: Heavy Insulated Mountaineering Boots ---
    foot_base = duplicate_obj(street_foot, "AlpineFootBase")
    v = np.empty((len(foot_base.data.vertices), 3), dtype=np.float32)
    n = np.empty((len(foot_base.data.vertices), 3), dtype=np.float32)
    foot_base.data.vertices.foreach_get("co", v.ravel())
    foot_base.data.vertices.foreach_get("normal", n.ravel())
    sole_w = smoothstep(0.012, 0.045, v[:, 2])
    v[:, 0] += n[:, 0] * 0.011 * sole_w
    v[:, 1] += n[:, 1] * 0.011 * sole_w
    v[:, 2] += 0.068 * smoothstep(0.070, 0.105, v[:, 2])
    foot_base.data.vertices.foreach_set("co", v.ravel())
    foot_base.data.update()
    foot_base.data.materials.clear()
    foot_base.data.materials.append(aboot_mat)
    foot_base.data.materials.append(orange_trim_mat)
    f_centers = np.array([list(p.center) for p in foot_base.data.polygons], dtype=np.float32)
    rand_band = (f_centers[:, 2] > 0.024) & (f_centers[:, 2] < 0.046)
    foot_base.data.polygons.foreach_set("material_index", np.where(rand_band, 1, 0).astype(np.int32))
    copy_weights_from_donor(foot_base, hero_obj, rig, smooth_iters=1)
    add_shape_keys(foot_base, include_blink=False)

    # --- 4. Alpine Headgear: Knit Beanie + Glacier Goggles ---
    alpine_headgear = build_alpine_headgear(hero_obj, rig, tmp)

    return alpine_top, bot_base, foot_base, alpine_headgear


# ---------------------------------------------------------------------------
# Master cook pipeline
# ---------------------------------------------------------------------------

def save_slot_blend(rig, obj, blend_path: Path, keep_actions: bool = False):
    """Save a self-contained single-slot .blend containing only [rig, obj]."""
    import bpy

    prev_hidden = {}
    for o in bpy.data.objects:
        if o not in (rig, obj):
            prev_hidden[o] = (o.hide_viewport, o.hide_render)
            o.hide_viewport = True
            o.hide_render = True
    rig.hide_viewport = False
    rig.hide_render = False
    obj.hide_viewport = False
    obj.hide_render = False
    rig.data.pose_position = "REST"

    saved_anim = None
    saved_fake = {}
    if not keep_actions:
        if rig.animation_data:
            saved_anim = rig.animation_data.action
            rig.animation_data_clear()
        for a in list(bpy.data.actions):
            saved_fake[a] = a.use_fake_user
            a.use_fake_user = False

    bpy.context.view_layer.update()
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path), copy=True)

    for o, (hv, hr) in prev_hidden.items():
        o.hide_viewport = hv
        o.hide_render = hr
    if not keep_actions:
        for a, fu in saved_fake.items():
            a.use_fake_user = fu
        if saved_anim is not None:
            anim = rig.animation_data_create()
            anim.action = saved_anim


def build_blends(argv):
    import bpy
    import numpy as np
    from cook_tripo_human import (
        coordinates,
        fit_rig,
        materials,
        orient,
        preserve_skin_normals,
        retarget_actions,
        weight_scan,
    )
    from retarget_human_asset import read_meshes, template

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--stage-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    stage = args.stage_dir.resolve()
    stage.mkdir(parents=True, exist_ok=True)

    # 1. Load canonical 22-bone template rig + 15 actions, orient & weight Tripo street hero
    rig = template(ROOT / "assets/characters/human-mannequin.blend")
    rest = {b.name: b.matrix_local.copy() for b in rig.data.bones}
    meshes = read_meshes(args.source)
    if len(meshes) != 1:
        raise ValueError("Expected single textured hero mesh")
    hero = meshes[0]
    hero.name = "HeroSource"
    orient(hero)
    hero["cwe_preserve_height"] = True
    fit_rig(hero, rig)
    weight_scan(hero, rig)

    materials(hero, stage)
    # Calibrate skin & hair shading properties cleanly
    hero.data.materials[1]["cwe_roughness_factor"] = 0.62
    hero.data.materials[1]["cwe_subsurface_color"] = (0.95, 0.30, 0.16)
    hero.data.materials[1]["cwe_specular_tint"] = (1.0, 0.96, 0.92)
    hero.data.materials[2]["cwe_specular_tint"] = (0.34, 0.25, 0.19)

    preserve_skin_normals(hero)
    retarget_actions(rig, rest)

    # Classify polygons of hero into anatomical & garment partitions
    mesh = hero.data
    n_polys = len(mesh.polygons)
    f_mat = np.empty(n_polys, dtype=np.int32)
    mesh.polygons.foreach_get("material_index", f_mat)
    f_xyz = np.array([list(p.center) for p in mesh.polygons], dtype=np.float32)
    fx, fy, fz = f_xyz[:, 0], f_xyz[:, 1], f_xyz[:, 2]

    is_hair = f_mat == 2
    is_cloth = f_mat == 0
    # Garment boundaries with clean 1.5 cm overlaps so zero gaps ever appear in extreme poses
    is_foot = is_cloth & (fz < 0.112)
    is_bottom = is_cloth & (fz >= 0.095) & (fz < 0.928) & (np.abs(fx) < 0.28)
    is_top = is_cloth & ((fz >= 0.892) | (np.abs(fx) >= 0.26)) & (~is_foot)

    # 2. Build HeroBody: keeps full photoreal head/neck/hands + under-cloth anatomical body regions
    body = duplicate_obj(hero, "HeroBody", keep_surface_normal=True)
    bv = coordinates(body.data)
    reg_attr = body.data.attributes["_BODY_REGION"]
    bn = np.empty((len(body.data.vertices), 3), dtype=np.float32)
    body.data.vertices.foreach_get("normal", bn.ravel())

    hair_verts = np.zeros(len(bv), dtype=bool)
    skin_neck_verts = np.zeros(len(bv), dtype=bool)
    for pi, poly in enumerate(body.data.polygons):
        if is_hair[pi]:
            for vi in poly.vertices:
                hair_verts[vi] = True
            poly.material_index = 1
        elif poly.material_index == 1:
            for vi in poly.vertices:
                if bv[vi, 2] > 1.38:
                    skin_neck_verts[vi] = True

    # Recess scalp slightly inside hair shell so skull never pokes through hair or beanie
    bv[hair_verts] -= bn[hair_verts] * 0.0045
    # Recess eye sockets subtly right at the iris aperture so glossy HeroEyes sit cleanly inside lids
    for ex, ey, ez in ((0.0324, -0.103, 1.6584), (-0.0406, -0.101, 1.6586)):
        dx = (bv[:, 0] - ex) / 0.0112
        dz = (bv[:, 2] - ez) / 0.0052
        in_eye = (dx * dx + dz * dz < 1.0) & (bv[:, 1] < -0.090)
        falloff = np.clip(1.0 - (dx * dx + dz * dz), 0.0, 1.0)
        bv[in_eye, 1] += 0.0046 * falloff[in_eye]
    for vi in range(len(bv)):
        x, y, z = bv[vi]
        r_idx = reg_attr.data[vi].value
        # Guarantee ALL exposed neck/head skin vertices (plus collar-overlap throat cylinder)
        # belong to RegionNeck / RegionHead so ZERO neck gap ever appears under any collar!
        if skin_neck_verts[vi] or (z >= 1.420 and abs(x) < 0.125):
            r_idx = 0 if z >= 1.545 else 1
        elif r_idx in (0, 1) and z < 1.410:
            r_idx = 2  # Torso
        elif r_idx == 4 and abs(x) > 0.365 and z < 0.935:
            r_idx = 5  # Hands
        elif r_idx == 5 and (abs(x) < 0.345 or z > 0.960):
            r_idx = 4  # Forearms
        reg_attr.data[vi].value = int(r_idx)
        if r_idx in (2, 3, 4, 6, 7, 8, 9):
            bv[vi] -= bn[vi] * 0.004
    body.data.vertices.foreach_set("co", bv.ravel())
    body.data.update()
    add_shape_keys(body, include_blink=True)

    # 3. Build HeroEyes & HeroHair & HeroHairTucked
    eyes = build_eyes_object(rig, stage)
    hair_full, hair_tucked = build_hair_objects(hero, is_hair, rig, stage)

    # 4. Build Casual Street modular garment slots directly from the 4K hero scan
    street_top = duplicate_obj(hero, "StreetTop")
    keep_polygons_by_mask(street_top, is_top)
    street_top.data.materials.clear()
    street_top.data.materials.append(hero.data.materials[0].copy())
    for p in street_top.data.polygons:
        p.material_index = 0
    sv = coordinates(street_top.data)
    sn = np.empty((len(sv), 3), dtype=np.float32)
    street_top.data.vertices.foreach_get("normal", sn.ravel())
    sv += sn * (0.0025 * smoothstep(0.96, 0.89, sv[:, 2]))[:, None]
    street_top.data.vertices.foreach_set("co", sv.ravel())
    street_top.data.update()
    add_shape_keys(street_top, include_blink=False)

    street_bot = duplicate_obj(hero, "StreetBottom")
    keep_polygons_by_mask(street_bot, is_bottom)
    street_bot.data.materials.clear()
    street_bot.data.materials.append(hero.data.materials[0].copy())
    for p in street_bot.data.polygons:
        p.material_index = 0
    add_shape_keys(street_bot, include_blink=False)

    street_foot = duplicate_obj(hero, "StreetFootwear")
    keep_polygons_by_mask(street_foot, is_foot)
    street_foot.data.materials.clear()
    street_foot.data.materials.append(hero.data.materials[0].copy())
    for p in street_foot.data.polygons:
        p.material_index = 0
    add_shape_keys(street_foot, include_blink=False)

    # 5. Build Field Survey Gear modular slots
    survey_top, survey_bot, survey_foot = build_survey_outfit(
        street_top, street_bot, street_foot, hero, rig, stage
    )

    # 6. Build Alpine Expedition modular slots
    alpine_top, alpine_bot, alpine_foot, alpine_headgear = build_alpine_outfit(
        street_top, street_bot, street_foot, hero, rig, stage
    )

    # 7. Save each modular slot to an isolated .blend for sequential cooking (max 1 Blender at a time)
    slot_specs = [
        (body, "hero-body.pbrbin", "24000,10000,4000", 2048, True),
        (eyes, "hero-eyes.pbrbin", "0", 512, False),
        (hair_full, "hero-hair.pbrbin", "12000,5000", 1024, False),
        (hair_tucked, "hero-hair-tucked.pbrbin", "6000,2500", 1024, False),
        (street_top, "outfit-street-top.pbrbin", "16000,6000", 2048, False),
        (street_bot, "outfit-street-bottom.pbrbin", "12000,5000", 2048, False),
        (street_foot, "outfit-street-footwear.pbrbin", "6000,2500", 2048, False),
        (survey_top, "outfit-survey-top.pbrbin", "18000,7000", 1024, False),
        (survey_bot, "outfit-survey-bottom.pbrbin", "14000,5500", 1024, False),
        (survey_foot, "outfit-survey-footwear.pbrbin", "6500,2500", 1024, False),
        (alpine_top, "outfit-alpine-top.pbrbin", "20000,8000", 1024, False),
        (alpine_bot, "outfit-alpine-bottom.pbrbin", "12000,5000", 1024, False),
        (alpine_foot, "outfit-alpine-footwear.pbrbin", "6000,2500", 1024, False),
        (alpine_headgear, "outfit-alpine-headgear.pbrbin", "6000,2500", 512, False),
    ]

    jobs = []
    for obj, filename, lods, max_tex, keep_actions in slot_specs:
        bpath = stage / f"{Path(filename).stem}.blend"
        save_slot_blend(rig, obj, bpath, keep_actions=keep_actions)
        jobs.append({
            "blend": str(bpath),
            "filename": filename,
            "lods": lods,
            "max_tex": max_tex,
            "keep_actions": keep_actions,
        })

    bones_ordered = [b.name for b in sorted(rig.data.bones, key=lambda b: (len(b.parent_recursive), b.name))]
    (stage / "jobs.json").write_text(json.dumps({"bones": bones_ordered, "jobs": jobs}, indent=2))
    print(f"Prepared {len(jobs)} modular wardrobe .blend files in {stage}")


def orchestrate():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "assets/characters/tripo/hero-street-male.glb")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "assets/characters/cooked")
    args = parser.parse_args()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    source = args.source.resolve()

    with tempfile.TemporaryDirectory(prefix="cwe-wardrobe-") as work:
        stage = Path(work)
        # Stage 1: Single Blender process authors all 14 modular slot .blends on the exact same fitted rig
        run_blender_cmd([
            "-P", str(Path(__file__).resolve()),
            "--",
            "--source", str(source),
            "--stage-dir", str(stage),
        ])

        meta = json.loads((stage / "jobs.json").read_text())
        manifest = {
            "version": 1,
            "source": str(source.relative_to(ROOT)),
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "skeleton_bones": meta["bones"],
            "morph_targets": ["muscle", "weight", "jaw_width", "brow_heavy", "height_prop", "blink"],
            "outfits": ["street", "survey", "alpine"],
            "presets": ["explorer", "heavy_miner", "lean_scout"],
            "assets": {},
        }

        # Stage 2: Sequentially strip non-body actions and cook each slot via cook_glb.py (strictly 1 Blender at a time)
        for job in meta["jobs"]:
            bpath = Path(job["blend"])
            out_file = out_dir / job["filename"]
            if not job["keep_actions"]:
                run_blender_cmd([
                    str(bpath),
                    "--python-expr",
                    "import bpy; [bpy.data.actions.remove(a) for a in list(bpy.data.actions)]; bpy.ops.wm.save_mainfile()",
                ], quiet=True)
            cooked_tmp = stage / job["filename"]
            run_blender_cmd([
                "-P", str(ROOT / "scripts/cook_glb.py"),
                "--",
                str(bpath),
                "--lods", job["lods"],
                "--max-tex", str(job["max_tex"]),
                "--no-ground-align",
                "-o", str(cooked_tmp),
            ])
            shutil.move(str(cooked_tmp), str(out_file))
            report_tmp = cooked_tmp.with_suffix(cooked_tmp.suffix + ".json")
            if report_tmp.exists():
                report_tmp.unlink()
            manifest["assets"][job["filename"]] = {"bytes": out_file.stat().st_size}
            print(f"COOKED {out_file.relative_to(ROOT)} ({out_file.stat().st_size / 1024.0:.1f} KB)")

        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"Done! Wrote {len(meta['jobs'])} modular wardrobe packages to {out_dir}")


if __name__ == "__main__":
    if in_blender():
        build_blends(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    else:
        orchestrate()
