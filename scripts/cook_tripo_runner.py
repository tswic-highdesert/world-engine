"""Cook the approved wingless Tripo Cliff Runner GLB with a clean game-asset bake pipeline:
1. Loads the untouched 486K-tri Tripo HD GLB (HighPoly) with its original 4K PBR maps.
2. Builds a clean 32K-tri manifold LowPoly (exact toes, claws, eyelids, ears, leaf tail)
   with a fresh, seam-clean Smart UV unwrap (~40 clean islands instead of 2,000 Voronoi shreds).
   After the bake the tail is reshaped longer and fuller (reshape_tail), on the game mesh and
   on the hero HighPoly alike, keeping UVs, fur mask and groom.
3. Bakes Albedo (Diffuse Color), Tangent-Space NormalGL, Ambient Occlusion, and Roughness
   from the 486K HighPoly onto the LowPoly at 2048x2048 with 16px gutter bleed, saving
   RAW un-tonemapped PNGs (NO AgX corruption!).
4. Writes CRF3 game binary (pos, normal, smoothNormal, clean UV, edge-relaxed furMask, groom, kind).
5. Saves hero Model Room cliff-runner.blend (full HighPoly + sculpted wings).

Run via:
  blender -b --factory-startup --python-exit-code 1 -P scripts/cook_tripo_runner.py -- --force-tex
"""
from collections import deque
from pathlib import Path
import math
import struct
import sys
import bpy
import bmesh
import mathutils
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CR_DIR = ROOT / "assets/creatures/cliff-runner"
DEFAULT_WINGLESS = CR_DIR / "cliff-runner-tripo-wingless.glb"
DEFAULT_V3 = CR_DIR / "cliff-runner-tripo-v3.glb"
WINGS_BLEND = CR_DIR / "runner-wings.blend"
HERO_BLEND = CR_DIR / "cliff-runner.blend"
FLIGHT_BIN = CR_DIR / "flight-body.bin"

TARGET_TRIS = 32000
TEX_SIZE = 2048
TARGET_SNOUT_TO_RUMP = 0.440  # metres
TARGET_PAW_SOLE_Y = -0.1605   # metres

# The tail as Tripo sculpted it, in engine space: rooted on the rump at
# TAIL_ROOT_Z and TAIL_SCULPT_LEN long, its centre line rising gently.
TAIL_ROOT_Z = 0.160
TAIL_SCULPT_LEN = 0.2224
# The game tail is longer and fuller: flight_mesh.hpp rig::tailLen and
# tailRestY() in flight_shader.hpp carry TAIL_LEN and tail_centre_y().
TAIL_STRETCH = 1.42
TAIL_LEN = TAIL_SCULPT_LEN * TAIL_STRETCH


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    glb = DEFAULT_WINGLESS if DEFAULT_WINGLESS.exists() else DEFAULT_V3
    force_tex = False
    i = 0
    while i < len(argv):
        if argv[i] == "--glb" and i + 1 < len(argv):
            glb = Path(argv[i + 1])
            i += 2
        elif argv[i] == "--force-tex":
            force_tex = True
            i += 1
        else:
            i += 1
    return glb, force_tex


def detect_scale_and_origin(bm):
    """Auto-measure raw Tripo world bounds (X fwd, -Y right, Z up) so snout-to-rump = 0.440 m,
    torso center sits at engine Z = 0, and paw soles sit at engine Y = -0.1605 m.
    """
    pts = np.array([(v.co.x, v.co.y, v.co.z) for v in bm.verts], dtype=np.float32)
    xmin, ymin, zmin = pts.min(axis=0)
    xmax, ymax, zmax = pts.max(axis=0)
    print(f"Raw welded bounds: X=[{xmin:.4f}..{xmax:.4f}] Y=[{ymin:.4f}..{ymax:.4f}] Z=[{zmin:.4f}..{zmax:.4f}]")

    x_span = xmax - xmin
    y_span = ymax - ymin
    rot_z = 0.0
    if y_span > x_span * 1.15:
        hi_y_z = pts[pts[:, 1] > ymin + 0.65 * y_span, 2].max()
        lo_y_z = pts[pts[:, 1] < ymin + 0.35 * y_span, 2].max()
        rot_z = -math.pi * 0.5 if hi_y_z >= lo_y_z else math.pi * 0.5
    else:
        hi_x_z = pts[pts[:, 0] > xmin + 0.65 * x_span, 2].max()
        lo_x_z = pts[pts[:, 0] < xmin + 0.35 * x_span, 2].max()
        if lo_x_z > hi_x_z:
            rot_z = math.pi
    if abs(rot_z) > 1e-3:
        rm = mathutils.Matrix.Rotation(rot_z, 4, "Z")
        for v in bm.verts:
            v.co = rm @ v.co
        bm.normal_update()
        pts = np.array([(v.co.x, v.co.y, v.co.z) for v in bm.verts], dtype=np.float32)
        xmin, ymin, zmin = pts.min(axis=0)
        xmax, ymax, zmax = pts.max(axis=0)

    y_mid = 0.5 * (ymin + ymax)
    if abs(y_mid) > 1e-4:
        for v in bm.verts:
            v.co.y -= y_mid
        pts[:, 1] -= y_mid

    paws = pts[pts[:, 2] < zmin + 0.06 * (zmax - zmin)]
    paw_x_front = float(paws[paws[:, 0] > np.median(paws[:, 0]), 0].mean()) if len(paws) else xmax * 0.4
    paw_x_hind = float(paws[paws[:, 0] <= np.median(paws[:, 0]), 0].mean()) if len(paws) else xmin * 0.2
    total_h = zmax - zmin
    rump_x = paw_x_hind - 0.14 * (paw_x_front - paw_x_hind)
    for xc in np.linspace(paw_x_hind, xmin, 60):
        sl = pts[np.abs(pts[:, 0] - xc) < 0.015]
        if len(sl) and (sl[:, 2].max() - sl[:, 2].min()) < 0.18 * total_h:
            rump_x = float(xc) + 0.025
            break
    snout_to_rump = max(0.25, float(xmax) - rump_x)
    scale = TARGET_SNOUT_TO_RUMP / snout_to_rump
    torso_x0 = 0.5 * (paw_x_front + paw_x_hind)
    torso_z0 = float(zmin) - (TARGET_PAW_SOLE_Y / scale)
    print(f"Auto-measured: snout={xmax:.4f}, rump={rump_x:.4f}, snout_to_rump={snout_to_rump:.4f}")
    print(f"  -> SCALE={scale:.4f}, TORSO_X0={torso_x0:.4f}, TORSO_Z0={torso_z0:.4f} (y_mid={y_mid:.5f})")
    return scale, torso_x0, torso_z0, rot_z, y_mid


def smoothstep(a, b, x):
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3.0 - 2.0 * t)


def is_tail_point(x, y, z):
    """Engine-space test for the sculpted tail (kind 74 in the game mesh)."""
    return z > TAIL_ROOT_Z and y > 0.025


def tail_centre_y(t):
    """Height of the reshaped tail's centre line, t from root (0) to tip (1)."""
    return 0.107 + 0.008 * t + 0.014 * t * t


def reshape_tail(x, y, z):
    """Lengthen and fill out the tail of an engine-space point (+X right, +Y up, -Z forward).

    The stalk grows TAIL_STRETCH times longer and a third thicker and the leaf
    vane a third taller. Nothing moves at the root, where length and girth
    keep the sculpt's own slope, so the rump stays seamless. Points off the
    tail come back unchanged.
    """
    if not is_tail_point(x, y, z):
        return x, y, z
    t = max(0.0, (z - TAIL_ROOT_Z) / TAIL_SCULPT_LEN)
    # Length: unit slope at the root, the full stretch from a third of the way out.
    run = t + (TAIL_STRETCH - 1.0) * t * smoothstep(0.0, 0.30, t)
    t_new = run / TAIL_STRETCH
    stalk = smoothstep(0.02, 0.20, t) * (1.0 - smoothstep(0.30, 0.45, t))
    vane = smoothstep(0.38, 0.62, t)
    tall = 1.0 + 0.34 * stalk + 0.32 * vane
    wide = 1.0 + 0.34 * stalk + 0.25 * vane
    centre = 0.107 + 0.007 * t
    return (
        x * wide,
        tail_centre_y(t_new) + (y - centre) * tall,
        TAIL_ROOT_Z + TAIL_SCULPT_LEN * run,
    )


def bake_clean_pbr_maps(high_obj, low_obj):
    """Bake 486K HighPoly PBR maps onto LowPoly's clean continuous UV unwrap at 2048x2048
    with 16px margin bleed. Saves RAW PNGs directly via image.save() (zero AgX tone-mapping!).
    """
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = False
    scene.render.bake.use_selected_to_active = True
    scene.render.bake.cage_extrusion = 0.015
    scene.render.bake.max_ray_distance = 0.030
    scene.render.bake.margin = 16
    scene.render.bake.margin_type = "ADJACENT_FACES"

    # Give LowPoly a dedicated bake target material with an active Image Texture node
    bake_mat = bpy.data.materials.new("LowPolyBakeMat")
    bake_mat.use_nodes = True
    nt = bake_mat.node_tree
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.select = True
    nt.nodes.active = tex_node
    low_obj.data.materials.clear()
    low_obj.data.materials.append(bake_mat)

    def select_pair():
        bpy.ops.object.select_all(action="DESELECT")
        high_obj.hide_viewport = False
        high_obj.hide_render = False
        low_obj.hide_viewport = False
        low_obj.hide_render = False
        high_obj.select_set(True)
        low_obj.select_set(True)
        bpy.context.view_layer.objects.active = low_obj

    def make_target_img(name, colorspace, fill=(0.5, 0.5, 0.5, 1.0)):
        img = bpy.data.images.new(name, TEX_SIZE, TEX_SIZE, alpha=False)
        img.colorspace_settings.name = colorspace
        arr = np.empty((TEX_SIZE, TEX_SIZE, 4), dtype=np.float32)
        arr[:] = fill
        img.pixels.foreach_set(arr.ravel())
        tex_node.image = img
        return img

    # 1. Bake Albedo (Diffuse Color only — direct unlit sRGB pigment from HighPoly!)
    print("Baking 2048x2048 Albedo (Diffuse Color)...")
    select_pair()
    scene.render.bake.use_pass_direct = False
    scene.render.bake.use_pass_indirect = False
    scene.render.bake.use_pass_color = True
    alb_img = make_target_img("BakeAlbedo", "sRGB", (0.65, 0.62, 0.58, 1.0))
    bpy.ops.object.bake(type="DIFFUSE")
    alb_path = CR_DIR / "runner-albedo.png"
    alb_img.filepath_raw = str(alb_path)
    alb_img.file_format = "PNG"
    alb_img.save()
    print(f"  Wrote {alb_path}")

    # 2. Bake Tangent-Space NormalGL (+X, +Y, +Z -> OpenGL tangent-space normal!)
    print("Baking 2048x2048 Tangent-Space NormalGL...")
    select_pair()
    scene.render.bake.normal_space = "TANGENT"
    scene.render.bake.normal_r = "POS_X"
    scene.render.bake.normal_g = "POS_Y"
    scene.render.bake.normal_b = "POS_Z"
    nrm_img = make_target_img("BakeNormal", "Non-Color", (0.5, 0.5, 1.0, 1.0))
    bpy.ops.object.bake(type="NORMAL")
    nrm_path = CR_DIR / "runner-normal.png"
    nrm_img.filepath_raw = str(nrm_path)
    nrm_img.file_format = "PNG"
    nrm_img.save()
    print(f"  Wrote {nrm_path}")

    # 3. Bake Roughness + Ambient Occlusion -> pack into runner-orm.png (R=AO, G=Roughness, B=0)
    print("Baking 2048x2048 Roughness & AO -> ORM...")
    select_pair()
    rough_img = make_target_img("BakeRough", "Non-Color", (0.72, 0.72, 0.72, 1.0))
    bpy.ops.object.bake(type="ROUGHNESS")

    select_pair()
    scene.cycles.samples = 24
    ao_img = make_target_img("BakeAO", "Non-Color", (1.0, 1.0, 1.0, 1.0))
    bpy.ops.object.bake(type="AO")

    r_arr = np.empty(TEX_SIZE * TEX_SIZE * 4, dtype=np.float32)
    ao_arr = np.empty(TEX_SIZE * TEX_SIZE * 4, dtype=np.float32)
    rough_img.pixels.foreach_get(r_arr)
    ao_img.pixels.foreach_get(ao_arr)
    r_arr = r_arr.reshape(TEX_SIZE, TEX_SIZE, 4)
    ao_arr = ao_arr.reshape(TEX_SIZE, TEX_SIZE, 4)

    orm_rgba = np.ones((TEX_SIZE, TEX_SIZE, 4), dtype=np.float32)
    orm_rgba[..., 0] = np.clip(ao_arr[..., 0], 0.0, 1.0)     # R = Ambient Occlusion
    orm_rgba[..., 1] = np.clip(r_arr[..., 0], 0.0, 1.0)      # G = Roughness
    orm_rgba[..., 2] = 0.0                                   # B = Metallic (0)
    orm_img = bpy.data.images.new("BakeORM", TEX_SIZE, TEX_SIZE, alpha=False)
    orm_img.colorspace_settings.name = "Non-Color"
    orm_img.pixels.foreach_set(orm_rgba.ravel())
    orm_path = CR_DIR / "runner-orm.png"
    orm_img.filepath_raw = str(orm_path)
    orm_img.file_format = "PNG"
    orm_img.save()
    print(f"  Wrote {orm_path}")

    # Wire the baked maps onto LowPoly's Principled BSDF for Cycles verification render!
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])

    def load_n(path, cs):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = bpy.data.images.load(str(path))
        n.image.colorspace_settings.name = cs
        return n

    n_alb = load_n(alb_path, "sRGB")
    n_orm = load_n(orm_path, "Non-Color")
    n_nrm = load_n(nrm_path, "Non-Color")
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nrm_map = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(n_alb.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(n_orm.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(n_nrm.outputs["Color"], nrm_map.inputs["Color"])
    nt.links.new(nrm_map.outputs["Normal"], bsdf.inputs["Normal"])


def classify_and_groom(pos, normal):
    """Engine-space (+X right, +Y up, -Z forward) vertex classification & groom."""
    x, y, z = pos.x, pos.y, pos.z
    ax = abs(x)

    # 1. Ears (pinnae)
    ear_score = (y - 0.215) + 0.55 * (ax - 0.024) + 0.30 * (z + 0.165)
    is_ear = (y > 0.210 and z > -0.205 and z < 0.04 and ax > 0.020 and ear_score > 0.015)

    # 2. Eyes & wet rhinarium nose tip (tight boxes so cheeks never reflect sky)
    is_nose = (z < -0.258 and 0.148 < y < 0.186 and ax < 0.015)
    is_eye = (-0.226 < z < -0.206 and 0.179 < y < 0.196 and 0.023 < ax < 0.036 and normal.z < 0.10)

    # 3. Real Tripo leaf-vaned tail
    is_tail = is_tail_point(x, y, z)

    if is_ear:
        kind = 71
    elif is_nose or is_eye:
        kind = 73
    elif is_tail:
        kind = 74
    else:
        kind = 70

    # --- Anatomical Fur Mask (0 on face/muzzle/cheeks/ears/eyes/paws/tail-leaf -> silky coat ONLY on furred body!) ---
    if kind in (71, 73):
        fur = 0.0
    elif kind == 74:
        # The stalk is furred as far as the leaf vane, which stays bare skin.
        vane_t = max(0.0, min(1.0, (z - 0.212) / 0.046))
        fur = 0.90 * (1.0 - vane_t)
    else:
        # The muzzle stays crisp painted Tripo skin. Cheeks and forehead carry the
        # shortest velvet, a third of the coat's length, which thickens down the neck.
        face_fade = 0.30 * smoothstep(-0.235, -0.190, z) + 0.70 * smoothstep(-0.190, -0.130, z)
        # Legs are sleek but furred down to the wrist and the hock, and the backs
        # of the paws carry the thinnest velvet. Toes and claws are bare.
        paw_fade = 0.30 * smoothstep(-0.152, -0.138, y) + 0.70 * smoothstep(-0.140, -0.118, y)
        limb_sleek = 0.62 + 0.38 * max(0.0, min(1.0, (y - (-0.095)) / 0.115))
        chest_ruff = math.exp(-((z + 0.135) / 0.062) ** 2) * max(0.0, min(1.0, (0.165 - y) / 0.095))
        back_plush = 0.78 + 0.18 * max(0.0, normal.y)
        fur = min(1.0, (back_plush * limb_sleek + 0.25 * chest_ruff) * paw_fade * face_fade)

    # --- Anatomical 3D Groom Direction ---
    if y < -0.02 and z < 0.165:
        raw_g = mathutils.Vector((math.copysign(0.08, x), -0.92, 0.38))
    elif kind == 74:
        raw_g = mathutils.Vector((0.0, -0.15, 0.98))
    elif kind == 71:
        raw_g = mathutils.Vector((math.copysign(0.55, x), 0.78, 0.28))
    elif z < -0.14 and y > 0.11:
        raw_g = mathutils.Vector((math.copysign(0.10, x), -0.30 if y < 0.15 else 0.10, 0.94))
    else:
        raw_g = mathutils.Vector((math.copysign(0.06, x), -0.32, 0.94))

    g = raw_g - normal * raw_g.dot(normal)
    if g.length < 1e-4:
        g = mathutils.Vector((0.0, 0.0, 1.0)) - normal * normal.z
    if g.length < 1e-4:
        g = mathutils.Vector((1.0, 0.0, 0.0))
    g.normalize()
    return kind, float(max(0.0, min(1.0, fur))), g


def smooth_normals_and_fur_mask(mesh, eng_pos, eng_norm, kinds, raw_fur, n_passes=14, f_passes=14):
    n_verts = len(mesh.vertices)
    adj = [[] for _ in range(n_verts)]
    for e in mesh.edges:
        a, b = e.vertices[0], e.vertices[1]
        adj[a].append(b)
        adj[b].append(a)

    sn = [n.copy() for n in eng_norm]
    for _ in range(n_passes):
        nxt = []
        for i in range(n_verts):
            nbs = adj[i]
            if not nbs:
                nxt.append(sn[i]); continue
            acc = mathutils.Vector((0.0, 0.0, 0.0))
            for j in nbs:
                acc += sn[j]
            blended = sn[i] * 0.42 + (acc / float(len(nbs))) * 0.58
            nxt.append(blended.normalized() if blended.length > 1e-5 else eng_norm[i])
        sn = nxt

    fm = list(raw_fur)
    pinned_zero = [
        (kinds[i] in (71, 73))
        or (kinds[i] == 74 and eng_pos[i].z > 0.262)
        or (eng_pos[i].y < -0.152)
        or (eng_pos[i].z < -0.240)
        for i in range(n_verts)
    ]
    for _ in range(f_passes):
        nxt = list(fm)
        for i in range(n_verts):
            if pinned_zero[i]:
                nxt[i] = 0.0; continue
            nbs = adj[i]
            if not nbs:
                continue
            avg = sum(fm[j] for j in nbs) / float(len(nbs))
            nxt[i] = 0.45 * fm[i] + 0.55 * avg
        fm = nxt
    return sn, fm


def save_hero_blend(glb_path, scale, torso_x0, torso_z0, rot_z, y_mid):
    """Save clean, real-scale, feet-on-Z=0 packed hero .blend for ./model-room."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    mesh_obj = [o for o in bpy.data.objects if o.type == "MESH"][0]
    mesh_obj.name = "CliffRunnerBody"
    mesh_obj.data.name = "CliffRunnerBodyMesh"

    bm = bmesh.new()
    bm.from_mesh(mesh_obj.data)
    mw = mesh_obj.matrix_world.copy()
    rz = mathutils.Matrix.Rotation(rot_z, 4, "Z")
    pts = [rz @ (mw @ v.co) for v in bm.verts]
    z_min = min(p.z for p in pts)
    for v, p in zip(bm.verts, pts):
        # Engine space, reshaped, then laid out Z-up with the soles on Z = 0.
        ex, ey, ez = reshape_tail(
            -(p.y - y_mid) * scale,
            (p.z - z_min) * scale + TARGET_PAW_SOLE_Y,
            -(p.x - torso_x0) * scale,
        )
        v.co = mathutils.Vector((ex, ez, ey - TARGET_PAW_SOLE_Y))
    bm.normal_update()
    bm.to_mesh(mesh_obj.data)
    bm.free()
    mesh_obj.matrix_world = mathutils.Matrix.Identity(4)
    for o in list(bpy.data.objects):
        if o != mesh_obj:
            bpy.data.objects.remove(o, do_unlink=True)

    if WINGS_BLEND.exists():
        with bpy.data.libraries.load(str(WINGS_BLEND), link=False) as (data_from, data_to):
            data_to.objects = [n for n in data_from.objects if "Wing" in n]
        for wobj in data_to.objects:
            if wobj is not None:
                bpy.context.scene.collection.objects.link(wobj)
                wobj.location.z = -TARGET_PAW_SOLE_Y
                bpy.context.view_layer.objects.active = wobj
                wobj.select_set(True)
                bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)
                wobj.select_set(False)
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(HERO_BLEND))
    print(f"Saved hero Model Room blend: {HERO_BLEND}")


def render_verify(obj, out_path):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 640
    scene.render.resolution_y = 480
    scene.view_settings.view_transform = "AgX"

    world = bpy.data.worlds.new("VerifyWorld")
    scene.world = world
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.30, 0.30, 0.32, 1.0)
    bg.inputs[1].default_value = 0.85

    def add_light(name, loc, rot_deg, energy, size):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy; ld.size = size
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc; lo.rotation_euler = [math.radians(a) for a in rot_deg]
        scene.collection.objects.link(lo)

    add_light("Key", (0.8, -1.0, 0.9), (55, 0, 35), 42, 0.9)
    add_light("Fill", (-1.0, -0.8, 0.4), (75, 0, -50), 20, 1.2)
    add_light("Rim", (-0.5, 1.1, 0.8), (115, 0, 155), 25, 0.8)

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 52
    cam = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    def look_at(pos, target):
        cam.location = mathutils.Vector(pos)
        cam.rotation_euler = (mathutils.Vector(target) - cam.location).to_track_quat("-Z", "Y").to_euler()

    views = [
        ("hero", (0.72, -0.72, 0.24), (0.03, 0.0, 0.04)),
        ("side", (0.03, -0.98, 0.06), (0.03, 0.0, 0.04)),
        ("rear", (-0.78, -0.45, 0.24), (0.03, 0.0, 0.04)),
        ("front", (0.88, 0.0, 0.14), (0.03, 0.0, 0.08)),
    ]
    paths = []
    for name, pos, tgt in views:
        look_at(pos, tgt)
        p = f"/tmp/cr-baked-{name}.png"
        scene.render.filepath = p
        bpy.ops.render.render(write_still=True)
        paths.append(p)

    imgs = [bpy.data.images.load(p) for p in paths]
    W, H = 640, 480
    grid = np.zeros((H * 2, W * 2, 4), dtype=np.float32)
    for idx, im in enumerate(imgs):
        arr = np.empty(W * H * 4, dtype=np.float32)
        im.pixels.foreach_get(arr)
        arr = arr.reshape(H, W, 4)
        gx = (idx % 2) * W
        gy = (1 - idx // 2) * H
        grid[gy:gy + H, gx:gx + W] = arr
    out = bpy.data.images.new("VerifyGrid", W * 2, H * 2)
    out.pixels.foreach_set(grid.ravel())
    out.filepath_raw = str(out_path)
    out.file_format = "PNG"
    out.save()
    print(f"Saved baked 4-view verification render: {out_path}")


def main():
    glb_path, force_tex = parse_args()
    print(f"Cooking & baking clean PBR from {glb_path}")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    high_obj = [o for o in bpy.data.objects if o.type == "MESH"][0]
    high_obj.name = "HighPoly"

    # 1. Bake HighPoly world transform + align to normalized raw coords (leaving its 4K UVs 100% intact!)
    bm_hi = bmesh.new()
    bm_hi.from_mesh(high_obj.data)
    mw = high_obj.matrix_world.copy()
    for v in bm_hi.verts:
        v.co = mw @ v.co
    bmesh.ops.remove_doubles(bm_hi, verts=bm_hi.verts, dist=1e-5)
    bm_hi.normal_update()

    # Drop any tiny floating Tripo crumbs
    bm_hi.verts.ensure_lookup_table()
    seen = set()
    comps = []
    for v in bm_hi.verts:
        if v.index in seen:
            continue
        comp = []
        dq = deque([v])
        seen.add(v.index)
        while dq:
            cur = dq.popleft()
            comp.append(cur)
            for e in cur.link_edges:
                nb = e.other_vert(cur)
                if nb.index not in seen:
                    seen.add(nb.index)
                    dq.append(nb)
        comps.append(comp)
    comps.sort(key=len, reverse=True)
    if len(comps) > 1:
        bmesh.ops.delete(bm_hi, geom=[v for c in comps[1:] for v in c], context="VERTS")
        bm_hi.normal_update()

    scale, torso_x0, torso_z0, rot_z, y_mid = detect_scale_and_origin(bm_hi)
    bm_hi.to_mesh(high_obj.data)
    bm_hi.free()
    high_obj.matrix_world = mathutils.Matrix.Identity(4)
    for p in high_obj.data.polygons:
        p.use_smooth = True

    # 2. Build clean 32K LowPoly copy with a BRAND-NEW seam-clean Smart UV unwrap!
    low_obj = high_obj.copy()
    low_obj.data = high_obj.data.copy()
    low_obj.name = "LowPoly"
    bpy.context.scene.collection.objects.link(low_obj)

    poly_count = len(low_obj.data.polygons)
    dec = low_obj.modifiers.new("GameLOD", "DECIMATE")
    dec.decimate_type = "COLLAPSE"
    dec.ratio = min(1.0, TARGET_TRIS / max(1, poly_count))
    dec.use_collapse_triangulate = True
    bpy.context.view_layer.objects.active = low_obj
    low_obj.select_set(True)
    bpy.ops.object.modifier_apply(modifier="GameLOD")

    # Clean topology (weld, recalculate outward normals, smooth shading)
    bm_lo = bmesh.new()
    bm_lo.from_mesh(low_obj.data)
    bmesh.ops.remove_doubles(bm_lo, verts=bm_lo.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm_lo, faces=bm_lo.faces)
    bm_lo.to_mesh(low_obj.data)
    bm_lo.free()
    for p in low_obj.data.polygons:
        p.use_smooth = True

    # Replace fragmented 2,000-island Tripo UV with a clean continuous Smart UV Project!
    while low_obj.data.uv_layers:
        low_obj.data.uv_layers.remove(low_obj.data.uv_layers[0])
    low_obj.data.uv_layers.new(name="CleanUV")
    bpy.ops.object.select_all(action="DESELECT")
    low_obj.select_set(True)
    bpy.context.view_layer.objects.active = low_obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(58.0), island_margin=0.010, area_weight=0.5, correct_aspect=True)
    bpy.ops.object.mode_set(mode="OBJECT")
    print(f"LowPoly ready: {len(low_obj.data.vertices)} verts, {len(low_obj.data.polygons)} tris with clean UV unwrap")

    # 3. Bake 486K HighPoly -> 32K LowPoly 2048x2048 PBR textures (ZERO AgX, 16px margin!)
    bake_clean_pbr_maps(high_obj, low_obj)

    # Render Cycles check of the baked 32K LowPoly alone!
    verify_obj = low_obj.copy()
    verify_obj.data = low_obj.data.copy()
    for v in verify_obj.data.vertices:
        v.co = mathutils.Vector(((v.co.x - torso_x0) * scale, v.co.y * scale, (v.co.z - torso_z0) * scale))
    bpy.context.scene.collection.objects.link(verify_obj)
    high_obj.hide_render = True
    low_obj.hide_render = True
    render_verify(verify_obj, "/tmp/cr-baked-verify.png")

    # 4. Pack CRF3 game binary with clean UVs, smooth normals, and relaxed furMask
    mesh = low_obj.data
    mesh.calc_loop_triangles()

    def raw_to_engine(v):
        return mathutils.Vector((-v.y * scale, (v.z - torso_z0) * scale, -(v.x - torso_x0) * scale))

    def engine_to_raw(p):
        return mathutils.Vector((torso_x0 - p.z / scale, -p.x / scale, p.y / scale + torso_z0))

    # Parts, fur and groom are read off the sculpt as Tripo made it. The tail
    # is reshaped afterwards, on the mesh itself, so that Blender works out
    # the new normals; the baked maps follow the UVs and need no second bake.
    v_sculpt = [raw_to_engine(v.co) for v in mesh.vertices]
    for v, p in zip(mesh.vertices, v_sculpt):
        v.co = engine_to_raw(mathutils.Vector(reshape_tail(p.x, p.y, p.z)))
    mesh.update()

    v_pos, v_norm, v_kind, v_fur_raw, v_groom = [], [], [], [], []
    for v, sculpt in zip(mesh.vertices, v_sculpt):
        n = mathutils.Vector((-v.normal.y, v.normal.z, -v.normal.x)).normalized()
        kind, fur, groom = classify_and_groom(sculpt, n)
        v_pos.append(raw_to_engine(v.co)); v_norm.append(n); v_kind.append(kind); v_fur_raw.append(fur); v_groom.append(groom)

    v_smooth_n, v_fur_relaxed = smooth_normals_and_fur_mask(mesh, v_sculpt, v_norm, v_kind, v_fur_raw)

    uv_layer = mesh.uv_layers.active.data
    vert_map = {}
    out_verts = []
    out_tris = []
    kind_counts = {70: 0, 71: 0, 73: 0, 74: 0}

    for tri in mesh.loop_triangles:
        tri_indices = []
        for li, vi in zip(tri.loops, tri.vertices):
            uv = uv_layer[li].uv
            key = (vi, round(uv.x * 8192), round(uv.y * 8192))
            idx = vert_map.get(key)
            if idx is None:
                p, n, sn = v_pos[vi], v_norm[vi], v_smooth_n[vi]
                kind, fur, groom = v_kind[vi], v_fur_relaxed[vi], v_groom[vi]
                kind_counts[kind] = kind_counts.get(kind, 0) + 1
                idx = len(out_verts)
                vert_map[key] = idx
                out_verts.append(struct.pack(
                    "<3f3f3f2ff3fB",
                    p.x, p.y, p.z,
                    n.x, n.y, n.z,
                    sn.x, sn.y, sn.z,
                    uv.x, uv.y,
                    fur,
                    groom.x, groom.y, groom.z,
                    kind,
                ))
            tri_indices.append(idx)
        out_tris.append(struct.pack("<3I", *tri_indices))

    FLIGHT_BIN.write_bytes(
        b"CRF3" + struct.pack("<II", len(out_verts), len(out_tris))
        + b"".join(out_verts) + b"".join(out_tris)
    )
    print(f"Wrote {FLIGHT_BIN}: {len(out_verts)} verts, {len(out_tris)} tris, {FLIGHT_BIN.stat().st_size} bytes")
    print("Vertex kind counts:", kind_counts)

    # 5. Save combined hero Model Room .blend
    save_hero_blend(glb_path, scale, torso_x0, torso_z0, rot_z, y_mid)


if __name__ == "__main__":
    main()
