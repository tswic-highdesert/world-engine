#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0"]
# ///
"""Cook the eight reef specimens. Requires Python with numpy, opencv-python and Pillow.

    uv run scripts/cook_underwater_assets.py --previews
    uv run scripts/cook_underwater_assets.py --validate

Blender 5.3 handles topology, UVs and LODs. Temporary geometry and maps stay in
out/. The standalone verifier reads the shipping binary, including its PNGs.
"""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "assets/underwater/tripo"
COOKED = ROOT / "assets/underwater/cooked"
WORK = ROOT / "out/underwater-stage35a"
PREVIEWS = ROOT / "out/underwater-stage35a-previews"
BLENDER = Path.home() / ".local/bin/blender"

LANDMARK = "reef macro landmark"
CORAL = "reef coral scatter"
SWIMMER = "hero marine swimmer"
BOID = "GPU boid fish"
# Height for seated props, nose-to-tail length for animals, in metres.
ASSETS = {
    "fluted-basalt-arch": (14, (28000, 12000, 3500), LANDMARK),
    "basalt-polyp-outcrop": (4.5, (22000, 9000, 2500), LANDMARK),
    "pearlescent-bulb-coral": (1.6, (18000, 7000, 2000), CORAL),
    "ochre-staghorn-coral": (2.2, (22000, 8500, 2200), CORAL),
    "crimson-ribbed-fan-coral": (1.8, (18000, 7000, 2000), CORAL),
    "amber-spore-drifter": (1.4, (18000, 7000, 2000), SWIMMER),
    "ribbon-fin-swimmer": (3.2, (20000, 8000, 2500), SWIMMER),
    "amber-reef-fish": (.35, (4500, 1800, 600), BOID),
}
# Linear radiance at full mask and the anatomical region used to derive it.
EMISSION = {
    "basalt-polyp-outcrop": ((.009, .54, .45), "cyan crevice polyps"),
    "pearlescent-bulb-coral": ((.17, .093, .041), "pearl bulb tissue"),
    "amber-spore-drifter": ((.52, .16, .014), "dorsal bladder chambers"),
    "ribbon-fin-swimmer": ((.015, .14, .16), "lateral skin stripe"),
}


def blender(script, *args):
    subprocess.run([str(BLENDER), "-b", "--factory-startup", "-t", "6",
                    "--python-exit-code", "1", "-P", str(script), "--",
                    *map(str, args)], check=True)


def trim_tail(bm):
    """Excise only the extra ventral spur. Interpolate the narrow cut lip into the fin."""
    import bmesh
    from mathutils import Vector
    # Tripo unit coordinates with Blender Z up. The two genuine fork tips lie
    # above this plane, the extra spur reaches z=-0.234 at x=-0.45.
    faces = [f for f in bm.faces if all(v.co.x < -.28 for v in f.verts)]
    # Preserve mesh order. Set traversal depends on Blender allocator addresses
    # and can change the triangulation at this cut between headless runs.
    edges = {e for f in faces for e in f.edges}
    verts = {v for f in faces for v in f.verts}
    geom = [v for v in bm.verts if v in verts] + [e for e in bm.edges if e in edges] + faces
    result = bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-6,
                                    plane_co=(-.40, 0, -.108),
                                    plane_no=(.12, 0, 1), clear_inner=True)
    rim = [e for e in result["geom_cut"] if isinstance(e, bmesh.types.BMEdge) and e.is_boundary]
    bm.edges.index_update()
    rim.sort(key=lambda e: e.index)
    if not rim:
        raise ValueError("Expected a cut across the lower caudal spur")
    # Each cap triangle inherits UVs from the adjacent skin. The center is
    # inset towards the ventral side to round the cut rather than leave a shelf.
    uv = bm.loops.layers.uv.active
    center = sum((e.verts[0].co + e.verts[1].co for e in rim), Vector()) / (2 * len(rim))
    center.z -= .003
    tip = bm.verts.new(center)
    for edge in rim:
        a = edge.link_loops[0]
        b = a.link_loop_next
        c = bm.faces.new((b.vert, a.vert, tip))
        c.smooth = True
        c.loops[0][uv].uv = b[uv].uv
        c.loops[1][uv].uv = a[uv].uv
        # Use nearby skin for each narrow triangle, including at atlas seams.
        adj = a.link_loop_prev[uv].uv
        c.loops[2][uv].uv = (a[uv].uv + b[uv].uv) * .55 - adj * .1
    rim_verts = {v for e in rim for v in e.verts}
    bmesh.ops.smooth_vert(bm, verts=[v for v in bm.verts if v in rim_verts],
                          factor=.35, use_axis_x=True, use_axis_y=True, use_axis_z=True)


def prepare_geometry(slug, folder):
    import bmesh
    import bpy
    import numpy as np
    from mathutils import Matrix, Vector
    if bpy.app.version[:2] != (5, 3):
        raise RuntimeError("Use Blender 5.3 for this cook")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(SOURCE / (slug + ".glb")))
    obj, = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    mesh = obj.data
    mesh.transform(obj.matrix_world)
    obj.matrix_world = Matrix.Identity(4)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    # glTF splits vertices at UV seams. Weld positions first. Loop UVs survive.
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-6)
    components = []
    for vertex in bm.verts:
        if vertex.tag:
            continue
        group = []
        pending = [vertex]
        vertex.tag = True
        while pending:
            v = pending.pop()
            group.append(v)
            for edge in v.link_edges:
                neighbor = edge.other_vert(v)
                if not neighbor.tag:
                    neighbor.tag = True
                    pending.append(neighbor)
        components.append(group)
    largest = max(map(len, components))
    removed = 0
    for group in components:
        # Measure both size and vertex count, so thin appendages survive.
        extent = np.ptp(np.array([v.co[:] for v in group]), axis=0).max()
        if len(group) < largest * .007 and extent < .035:
            bmesh.ops.delete(bm, geom=group, context="VERTS")
            removed += 1
    if slug == "ribbon-fin-swimmer":
        trim_tail(bm)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) != 3])
    bm.to_mesh(mesh)
    bm.free()
    # Decimate LOD0 before normalizing. Its final silhouette defines the
    # shipping bounds and the exact bottom or swim center.
    target, budgets, system = ASSETS[slug]
    dec = obj.modifiers.new("Close LOD", "DECIMATE")
    dec.ratio = budgets[0] / len(mesh.polygons)
    dec.use_collapse_triangulate = True
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=dec.name)
    mesh = obj.data
    mesh.calc_loop_triangles()
    uv = mesh.uv_layers.active.data
    if slug in ("amber-spore-drifter", "ribbon-fin-swimmer"):
        # Original unit coordinates for the anatomical emissive masks.
        np.savez(folder / "surface.npz",
                 uv=np.array([[uv[i].uv[:] for i in t.loops] for t in mesh.loop_triangles]),
                 xyz=np.array([[mesh.vertices[i].co[:] for i in t.vertices] for t in mesh.loop_triangles]))
    points = np.array([v.co[:] for v in mesh.vertices])
    low, high = points.min(axis=0), points.max(axis=0)
    anchor = (low + high) * .5
    swim = system in (SWIMMER, BOID)
    if not swim:
        anchor[2] = low[2]
    scale = target / (high - low)[0 if swim else 2]
    # +X nose turns to Blender +Y, which exports to engine -Z.
    mesh.transform(Matrix.Rotation(math.pi / 2, 4, "Z") @ Matrix.Scale(scale, 4)
                   @ Matrix.Translation(-Vector(anchor)))
    mesh.update()
    bpy.ops.export_scene.gltf(filepath=str(folder / "geometry.glb"), export_format="GLB",
                              use_selection=True, export_materials="NONE", export_texcoords=True,
                              export_normals=True, export_yup=True)
    print(f"{slug}: removed {removed} tiny islands; retained {len(mesh.polygons)} close triangles")


def read_glb(path):
    data = path.read_bytes()
    size, = struct.unpack_from("<I", data, 12)
    return json.loads(data[20:20 + size]), bytearray(data[28 + size:])


def image_blob(doc, buffer, texture):
    view = doc["bufferViews"][doc["images"][doc["textures"][texture]["source"]]["bufferView"]]
    start = view.get("byteOffset", 0)
    return buffer[start:start + view["byteLength"]]


def write_glb(path, doc, buffer):
    buffer.extend(b'\0' * (-len(buffer) % 4))
    doc["buffers"][0]["byteLength"] = len(buffer)
    data = json.dumps(doc, separators=(",", ":")).encode()
    data += b' ' * (-len(data) % 4)
    path.write_bytes(struct.pack("<4sIIII", b"glTF", 2, 28 + len(data) + len(buffer),
                                 len(data), 0x4E4F534A) + data
                     + struct.pack("<II", len(buffer), 0x004E4942) + buffer)


def smooth(low, high, value):
    import numpy as np
    t = np.clip((value - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def anatomy(slug, folder, size):
    """Rasterize a local-space tissue selection into its original UV islands."""
    import cv2
    import numpy as np
    surface = np.load(folder / "surface.npz")
    x, lateral, z = surface["xyz"].mean(axis=1).T
    if slug == "amber-spore-drifter":
        weight = smooth(-.12, -.045, x) * (1 - smooth(.29, .36, x)) * smooth(-.045, .065, z)
        weight *= 1 - smooth(.12, .18, abs(lateral))
    else:
        # Narrow bilateral stripe along the upper flank, away from dorsal and wing fins.
        weight = (smooth(-.31, -.16, x) * (1 - smooth(.27, .40, x))
                  * (1 - smooth(.006, .024, abs(z - (.031 + .060 * x))))
                  * smooth(.014, .035, abs(lateral)) * (1 - smooth(.08, .12, abs(lateral))))
    coords = surface["uv"] * [1, -1] + [0, 1]
    triangles = np.rint((coords * size - .5) * 16).astype(np.int32)
    mask = np.zeros((size, size), np.uint8)
    for tri, w in zip(triangles, weight):
        cv2.fillConvexPoly(mask, tri, float(w * 255), shift=4)
    # Small gutter keeps mip filtering continuous across UV seams.
    return cv2.GaussianBlur(cv2.dilate(mask, np.ones((3, 3), np.uint8)), (0, 0), 1.1) / 255.


def retexture(slug, folder):
    import cv2
    import numpy as np
    from PIL import Image
    source, blob = read_glb(SOURCE / (slug + ".glb"))
    old = source["materials"][0]
    size = 512 if ASSETS[slug][2] == BOID else 2048
    def read(index):
        image = Image.open(io.BytesIO(image_blob(source, blob, index))).convert("RGB")
        return np.asarray(image.resize((size, size), Image.Resampling.LANCZOS), dtype=np.float32) / 255

    pbr = old["pbrMetallicRoughness"]
    rgb = read(pbr["baseColorTexture"]["index"])
    normal = read(old["normalTexture"]["index"]) * 2 - 1
    orm = read(pbr["metallicRoughnessTexture"]["index"])
    r, g, b = rgb.transpose(2, 0, 1)
    lum = .2126*r + .7152*g + .0722*b
    # Close narrow ink grooves, then compress broad baked shading. Work on
    # value alone to keep mineral bands, epithelial markings and eyes distinct.
    closing = cv2.morphologyEx(lum, cv2.MORPH_CLOSE,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    value = .24 * lum + .76 * closing
    broad = cv2.GaussianBlur(value, (0, 0), 12)
    lift = np.clip((value + .045) / (lum + .045), .85, 2.8)
    base = rgb * lift[..., None]
    base *= np.clip((.52 / (broad + .12)) ** .29, .87, 1.45)[..., None]
    rng = np.random.default_rng(3517)
    grain = rng.standard_normal(lum.shape, dtype=np.float32)
    pores = cv2.GaussianBlur(grain, (0, 0), 1.4)
    veins = cv2.GaussianBlur(grain, (0, 0), 3.2)
    # Atlas-sized stochastic fields, with no tiled noise patch.
    rock = "basalt" in slug
    if rock:
        height = .12 * grain + .80 * pores + .5 * np.maximum(pores - .09, 0)
        base = base * (.88 * np.array([.94, .98, 1.04])) + .037
        rough = .70 + .08 * orm[..., 1] + .055 * grain
    elif slug in ("ochre-staghorn-coral", "crimson-ribbed-fan-coral"):
        height = .07 * grain - 1.45 * np.maximum(pores - .12, 0) + .23 * veins
        tint = [1.12, .89, .77] if slug.startswith("ochre") else [1.12, .76, .85]
        base *= tint
        rough = .49 + .17 * orm[..., 1] + .04 * grain
    else:
        height = .035 * grain + .22 * pores
        rough = .25 + .17 * orm[..., 1] + .025 * grain
    mask = None
    if slug == "basalt-polyp-outcrop":
        mask = smooth(.04, .23, np.minimum(g, b) - r) * smooth(.15, .42, g)
        rough = rough * (1-mask) + (.31 + .025 * grain) * mask
        mask *= .10 + .90 * smooth(.22, .90, g) ** 1.8
    elif slug == "pearlescent-bulb-coral":
        mask = smooth(.28, .55, lum) * (1 - smooth(.09, .29, r-b))
        rough = rough * (1-mask) + np.clip(.209 + .029 * grain, .15, .28) * mask
        height *= 1 - .72 * mask
    elif slug in ("amber-spore-drifter", "ribbon-fin-swimmer"):
        mask = anatomy(slug, folder, size).astype(np.float32)
        if slug.startswith("amber"):
            mask *= smooth(.14, .42, r-b) * smooth(.26, .85, r) ** 1.7
        else:
            base *= [.90, 1.035, 1.055]
            rough = .18 + .16 * orm[..., 1] + .025 * grain
    # Preserve scanned macro relief. Perturb its tangent-space slopes with
    # crystal facets, coral pores or fine wet skin grain.
    dy, dx = np.gradient(height)
    normal[..., 0] -= dx
    normal[..., 1] += dy  # PNG rows run down the image.
    normal /= np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1e-5)
    base *= (1 + .014 * grain + .045 * pores)[..., None]
    orm[..., 0] = 1  # no baked lighting in AO
    orm[..., 1] = np.clip(rough, .12, .96)
    orm[..., 2] = 0  # wet organic tissue and basalt are dielectrics

    doc, data = read_glb(folder / "geometry.glb")
    doc["images"], doc["textures"] = [], []
    def texture(name, pixels):
        out = io.BytesIO()
        Image.fromarray(np.uint8(np.clip(pixels * 255 + .5, 0, 255))).save(out, format="PNG")
        png = out.getvalue()
        data.extend(b'\0' * (-len(data) % 4))
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(data), "byteLength": len(png)})
        data.extend(png)
        doc["images"].append({"name": name, "bufferView": len(doc["bufferViews"])-1, "mimeType": "image/png"})
        index = len(doc["images"]) - 1
        doc["textures"].append({"source": index})
        return {"index": index}

    mat = {"name": slug, "pbrMetallicRoughness": {"baseColorTexture": texture("Pigment", base),
           "metallicRoughnessTexture": texture("Wet surface ORM", orm)},
           "normalTexture": texture("Surface normal", normal * .5 + .5)}
    if mask is not None:
        radiance = np.array(EMISSION[slug][0])
        strength = max(1., radiance.max())
        linear = mask[..., None] * radiance / strength
        srgb = np.where(linear <= .0031308, 12.92 * linear, 1.055 * linear ** (1/2.4) - .055)
        mat.update(emissiveTexture=texture("Tissue emission", srgb), emissiveFactor=[1, 1, 1])
        if strength > 1:
            mat["extensions"] = {"KHR_materials_emissive_strength": {"emissiveStrength": strength}}
            doc.setdefault("extensionsUsed", []).append("KHR_materials_emissive_strength")
    doc["materials"] = [mat]
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            if "TEXCOORD_0" not in prim["attributes"]:
                raise ValueError("Missing UVs")
            prim["material"] = 0
    write_glb(folder / (slug + ".glb"), doc, data)


def compare_turntables(slug):
    from PIL import Image, ImageDraw
    name = slug + "-turntable.png"
    with Image.open(SOURCE / "previews" / name) as original, Image.open(PREVIEWS / name) as cleaned:
        w, h = cleaned.width // 4, cleaned.height
        sheet = Image.new("RGB", (4*w, 2*(h+20)))
        labels = ImageDraw.Draw(sheet)
        for i in range(4):
            x, y = (i % 2) * 2*w, (i // 2) * (h+20)
            for j, (im, label) in enumerate(((original, "Tripo source"), (cleaned, "Reworked LOD 0"))):
                sheet.paste(im.crop((i*w, 0, (i+1)*w, h)), (x+j*w, y+20))
                labels.text((x+j*w+10, y+3), label, fill="white")
        sheet.save(PREVIEWS / (slug + "-comparison.png"))


def inspect_package(slug, path, authored_glb=None):
    import numpy as np
    from PIL import Image
    budget = ASSETS[slug][1]
    swim = ASSETS[slug][2] in (SWIMMER, BOID)
    buf = io.BytesIO(path.read_bytes())
    def unpack(fmt):
        s = struct.Struct("<" + fmt)
        return s.unpack(buf.read(s.size))
    def require(ok, message):
        if not ok:
            raise ValueError(f"{slug}: {message}")
    require(buf.read(8) == b"CWEPBR1\0", "bad magic")
    version, flags, lods, parts, mats, textures, subs, verts, indices = unpack("9I")
    require((version, flags, lods, parts, mats, subs) == (1, 0, 3, 1, 1, 3), "unexpected header")
    box = np.array(unpack("10f"))
    low, high = box[:3], box[3:6]
    dims = high-low
    require(np.isclose(dims[2 if swim else 1], ASSETS[slug][0], atol=1e-4), "incorrect size")
    require(np.allclose((high+low)[[0, 2]], 0, atol=1e-4), "off-center X/Z")
    require(abs(high[1]+low[1] if swim else low[1]) < 1e-4, "incorrect vertical pivot")
    ranges = [unpack("2I") for _ in range(lods)]
    require(ranges == [(0, 1), (1, 1), (2, 1)], "incorrect LOD ranges")
    part = unpack("i9fI")
    require(part[:4] == (-1, 0., 0., 0.), "incorrect root pivot")
    buf.read(part[-1])
    mat = unpack("12f2I4iI")
    buf.read(mat[-1])
    maps = mat[14:18]
    require(len(set(maps[:3])) == 3 and all(0 <= i < textures for i in maps[:3]), "missing PBR maps")
    require((0 <= maps[3] < textures) if slug in EMISSION else maps[3] == -1, "incorrect emission map")
    if authored_glb:
        doc, data = read_glb(authored_glb)
        material = doc["materials"][0]
        pbr = material["pbrMetallicRoughness"]
        authored_maps = {maps[0]: pbr["baseColorTexture"], maps[1]: material["normalTexture"],
                         maps[2]: pbr["metallicRoughnessTexture"]}
        if slug in EMISSION:
            authored_maps[maps[3]] = material["emissiveTexture"]
    for i in range(textures):
        w, h, ch, srgb, n = unpack("5I")
        img = Image.open(io.BytesIO(buf.read(n)))
        require(img.format == "PNG" and img.size == (w, h) and len(img.getbands()) == ch, "invalid texture")
        require(bool(srgb) == (i in (maps[0], maps[3])), "wrong texture color space")
        pixels = np.asarray(img)
        if authored_glb:
            png = image_blob(doc, data, authored_maps[i]["index"])
            expected = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
            require(np.array_equal(pixels[..., :3], expected), "packed texture differs from authored map")
        if i == maps[3]:
            require(pixels.max() > 32 and (pixels.max(axis=2) == 0).mean() > .1, "empty or unmasked emission")
            require(min(mat[6:9]) > 0, "zero emissive factor")
        if i == maps[2]:
            require(pixels[..., 1].std() > 1, "uniform roughness")
    counts, first = [], 0
    for j in range(lods):
        lod, part, material, start, count = unpack("5I")
        require((lod, part, material, start) == (j, 0, 0, first) and count % 3 == 0, "invalid submesh")
        counts.append(count // 3)
        require(budget[j]-2 <= counts[-1] <= budget[j], f"LOD {j} has {counts[-1]} triangles")
        first += count
    vertices = np.frombuffer(buf.read(verts * 48), "<f4").reshape(verts, 12)
    idx = np.frombuffer(buf.read(indices * 4), "<u4")
    require(first == len(idx) == indices and idx.max() < verts and not buf.read(1), "invalid indices or file size")
    require(np.isfinite(vertices).all(), "nonfinite vertex")
    require(np.allclose(np.linalg.norm(vertices[:, 3:6], axis=1), 1, atol=.001), "invalid normals")
    require(np.ptp(vertices[:, 10:12], axis=0).min() > .8, "missing UV range")
    first = 0
    for j, count in enumerate(counts):
        pos = vertices[idx[first:first+count*3], :3]
        require(np.allclose(pos.min(axis=0), low, atol=2e-6)
                and np.allclose(pos.max(axis=0), high, atol=2e-6), f"incorrect LOD {j} bounds")
        first += count * 3
    source = SOURCE / (slug + ".glb")
    return {"slug": slug, "source_glb": str(source.relative_to(ROOT)),
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "cooked": str((COOKED / path.name).relative_to(ROOT)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size,
            "lod_triangles": counts, "dimensions_xyz_m": dims.tolist(),
            "pivot": "swim-centered" if swim else "bottom-center", "forward_axis": "-Z",
            "up_axis": "+Y", "subsystem": ASSETS[slug][2],
            "emissive": {"region": EMISSION[slug][1], "peak_linear_rgb": EMISSION[slug][0]}
                        if slug in EMISSION else None,
            "sss": "Warm masked emission approximates subsurface light in bulb tissue."
                   if slug == "pearlescent-bulb-coral" else None}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previews", action="store_true", help="Also render cleaned four-angle Cycles strips")
    p.add_argument("--validate", action="store_true", help="Check all packages and compare manifest")
    p.add_argument("--asset", choices=ASSETS, help="Rebuild a single specimen")
    args = p.parse_args()
    staged = {}
    if not args.validate:
        import cv2
        import fcntl
        cv2.setNumThreads(2)
        WORK.mkdir(parents=True, exist_ok=True)
        # One writer owns temporary GLBs and the installed manifest at a time.
        cook_lock = (WORK / "cook.lock").open("a")
        fcntl.flock(cook_lock, fcntl.LOCK_EX)
        for slug in ([args.asset] if args.asset else ASSETS):
            folder = WORK / slug
            folder.mkdir(parents=True, exist_ok=True)
            blender(Path(__file__).resolve(), "geometry", slug, folder)
            retexture(slug, folder)
            glb = folder / (slug + ".glb")
            cooked = glb.with_suffix(".pbrbin")
            _, budgets, system = ASSETS[slug]
            align = ["--no-ground-align"] if system in (SWIMMER, BOID) else []
            blender(ROOT / "scripts/cook_glb.py", glb, "-o", cooked, "--lods",
                    f"0,{budgets[1]},{budgets[2]}", "--merge-parts", "--match-lod-bounds", *align)
            inspect_package(slug, cooked, glb)
            if args.previews:
                blender(ROOT / "scripts/render_glb_turntable.py", glb, PREVIEWS, "--yaw-offset", 180, "--fit")
                compare_turntables(slug)
            staged[slug] = cooked

    # Validate the complete proposed set before replacing any installed file.
    # Partial cooks in a fresh checkout simply keep the remaining entries absent.
    records = []
    for slug in ASSETS:
        path = staged.get(slug, COOKED / (slug + ".pbrbin"))
        if args.validate or path.exists():
            records.append(inspect_package(slug, path))
    manifest = json.dumps({"format": "CWEPBR1", "version": 1, "units": "metres",
                           "blender": "5.3", "assets": records}, indent=2) + "\n"
    path = COOKED / "manifest.json"
    if args.validate:
        if path.read_text() != manifest:
            raise ValueError("Manifest does not match shipping packages")
        print(f"Validated {len(records)} packages, {3*len(records)} LODs")
    else:
        COOKED.mkdir(parents=True, exist_ok=True)
        for cooked in staged.values():
            cooked.replace(COOKED / cooked.name)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(manifest)
        tmp.replace(path)


if __name__ == "__main__":
    if "--" in sys.argv and sys.argv[sys.argv.index("--")+1:][:1] == ["geometry"]:
        _, asset, workdir = sys.argv[sys.argv.index("--")+1:]
        prepare_geometry(asset, Path(workdir))
    else:
        main()
