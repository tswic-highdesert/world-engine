#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["numpy==2.5.5", "pillow==13.0.0"]
# ///
"""Cook all abyssal specimens with Blender 5.3.0 and the engine's stock LOD writer.

    uv run scripts/cook_abyssal_vents_assets.py
    uv run scripts/cook_abyssal_vents_assets.py --validate

Inputs are the original GLBs and reviewed source strips. Keep the original UVs,
delit pigment and tangent-space relief. Calibrate 2K material maps separately
from geometry so the optional linear SSS mask survives in the unused ORM alpha.
The current prop shader reads ORM.rgb. SSS is reserved for the biome shader.
"""
import argparse
from dataclasses import dataclass
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cook_underwater_assets import ROOT, image_blob, read_glb, smooth

BASE = ROOT / "assets/abyssal-vents"
SOURCE = BASE / "tripo"
COOKED = BASE / "cooked"
# Override with CWE_BLENDER on hosts that install Blender 5.3.0 elsewhere.
BLENDER = os.environ.get("CWE_BLENDER", "/usr/local/bin/blender")
SIZE = 2048


@dataclass(frozen=True)
class Specimen:
    # Engine-space axis and extent in metres at neutral pose.
    axis: str
    metres: float
    lods: tuple
    roughness: tuple
    qa: str
    emission: str = ""
    sss: str = ""
    swimmer: bool = False


ASSETS = {
    "black-smoker-chimney": Specimen("Y", 8., (36000, 16000, 5000), (.27, .59),
        "Two vent mouths, overhanging flanges and continuous sulfide base.", "2200 K vent mouths and oxidized fissures"),
    "fissure-sulfide-mound": Specimen("X", 5., (28000, 12000, 3600), (.28, .60),
        "Diagonal fissure remains open between the terraced lips.", "2200 K recessed orange fissure walls"),
    "pillow-lava-basalt": Specimen("X", 2.8, (22000, 9000, 2500), (.24, .56),
        "Cooling cracks follow joined pillows across front and rear."),
    "sulfur-fissure-arch": Specimen("Y", 9., (36000, 16000, 5000), (.32, .67),
        "Removed a five-vertex chip at the foot. Clear passage beneath the banded lintel."),
    "manganese-nodule-cluster": Specimen("X", .42, (16000, 6500, 1800), (.31, .62),
        "Joined nodules retain concentric crusts on the exposed faces."),
    "vent-clam-bed-outcrop": Specimen("Z", 1.4, (24000, 10000, 3000), (.30, .61),
        "Source slab stood on edge. Seated shell-side up with basalt underneath."),
    "riftia-tube-worm-cluster": Specimen("Y", 1.65, (32000, 14000, 4200), (.29, .55),
        "Segmented tubes meet the holdfast. Crimson plumes have broad solid lobes.", sss="crimson gill plumes"),
    "pompeii-sulfide-worm-colony": Specimen("Y", .36, (24000, 10000, 3000), (.31, .63),
        "Coiled tubes and open rims surround the dark mineral substrate."),
    "euplectella-glass-sponge": Specimen("Y", .46, (32000, 15000, 5000), (.23, .47),
        "Removed a free internal fragment from the lower basket. Open lattice and holdfast retained.",
        "faint cyan upper silica lattice", "pale silica lattice"),
    "stalked-chalice-glass-sponge": Specimen("Y", .85, (20000, 8000, 2300), (.24, .48),
        "Continuous twisted stalk, cupped interior and uneven lip.", "cyan cup rim", "cream chalice wall"),
    "bioluminescent-sea-pen": Specimen("Y", .75, (26000, 11000, 3500), (.24, .46),
        "Paired colonies have distinct fronds and a common mineral base.", "cyan margins and amber polyp fronds"),
    "abyssal-stalked-crinoid": Specimen("Y", .8, (28000, 12000, 3700), (.33, .60),
        "Root cirri grip the rock. Segmented stalk and crown read from all sides."),
    "abyssal-angler-predator": Specimen("Z", .62, (30000, 12500, 3800), (.20, .43),
        "Arched lure attaches above the jaw. Fangs and neutral tail remain distinct.",
        "cyan and amber esca; lateral photophores", swimmer=True),
    "blind-vent-crab": Specimen("X", .48, (28000, 12000, 3600), (.27, .51),
        "Splayed legs, asymmetric claws and ivory carapace form one connected shell."),
    "abyssal-leviathan-eel": Specimen("Z", 12., (32000, 14000, 4200), (.21, .45),
        "Straight long axis, paired fins and continuous flank rows. Tail is short and blunt.",
        "amber and cyan flank photophores", swimmer=True),
    "abyssal-dumbo-octopod": Specimen("Y", .38, (28000, 12000, 3600), (.18, .41),
        "Hovering mantle and webbed arms. Rear mantle carries a coarse amber relief patch.",
        "low amber mantle markings", "pearl mantle and fins", swimmer=True),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def prepare_geometry(slug, folder):
    import bmesh
    import bpy
    import numpy as np
    from mathutils import Matrix, Vector

    require(bpy.app.version == (5, 3, 0), "This recipe requires Blender 5.3.0")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(SOURCE / f"{slug}.glb"))
    obj, = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    mesh = obj.data
    mesh.transform(obj.matrix_world)
    obj.parent = None
    obj.matrix_world = Matrix.Identity(4)
    mesh.materials.clear()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-6)
    groups = []
    for seed in bm.verts:
        if seed.tag:
            continue
        group = [seed]
        seed.tag = True
        for vertex in group:
            for edge in vertex.link_edges:
                other = edge.other_vert(vertex)
                if not other.tag:
                    other.tag = True
                    group.append(other)
        groups.append(group)
    # Keep all intentional scan geometry. Both exceptions were measured in the
    # welded source, one below the arch and one inside the lower silica basket.
    expected = {"sulfur-fissure-arch": 5, "euplectella-glass-sponge": 224}.get(slug)
    detached = sorted(groups, key=len)[:-1]
    require([len(g) for g in detached] == ([expected] if expected else []),
            f"{slug}: unexpected detached component; review the new source")
    for group in detached:
        bmesh.ops.delete(bm, geom=group, context="VERTS")
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    require(all(e.is_manifold and e.is_contiguous for e in bm.edges) and bm.calc_volume(signed=True) > 0,
            f"{slug}: open, inconsistently wound or inverted surface")
    bm.to_mesh(mesh)
    bm.free()
    spec = ASSETS[slug]
    dec = obj.modifiers.new("Close LOD", "DECIMATE")
    dec.ratio = spec.lods[0] / len(mesh.polygons)
    dec.use_collapse_triangulate = True
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=dec.name)
    mesh = obj.data
    # +X front becomes Blender +Y (engine -Z). Rotate the clam slab flat first.
    if slug == "vent-clam-bed-outcrop":
        mesh.transform(Matrix.Rotation(-math.pi / 2, 4, "Y"))
    mesh.transform(Matrix.Rotation(math.pi / 2, 4, "Z"))
    points = np.array([v.co[:] for v in mesh.vertices])
    low, high = points.min(axis=0), points.max(axis=0)
    anchor = (low + high) * .5
    if not spec.swimmer:
        anchor[2] = low[2]
    scale = spec.metres / (high - low)["XZY".index(spec.axis)]
    mesh.transform(Matrix.Scale(scale, 4) @ Matrix.Translation(-Vector(anchor)))
    mesh.update()
    bpy.data.orphans_purge(do_recursive=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / f"{slug}.blend"))


def unpack(stream, fmt):
    layout = struct.Struct("<" + fmt)
    return layout.unpack(stream.read(layout.size))


def read_geometry(stream):
    require(stream.read(8) == b"CWEPBR1\0", "bad magic")
    version, flags, lods, parts, mats, textures, subs, vertices, indices = unpack(stream, "9I")
    require((version, flags, lods, parts, mats, subs) == (1, 0, 3, 1, 1, 3), "unexpected layout")
    bounds = unpack(stream, "10f")
    require([unpack(stream, "2I") for _ in range(lods)] == [(0, 1), (1, 1), (2, 1)], "bad LOD ranges")
    part = unpack(stream, "i9fI")
    require(part[:4] == (-1, 0., 0., 0.), "bad root pivot")
    stream.read(part[-1])
    return bounds, textures, vertices, indices


def geometry_arrays(stream, nv, ni):
    import numpy as np
    counts = []
    start = 0
    for lod in range(3):
        level, part, mat, offset, count = unpack(stream, "5I")
        require((level, part, mat, offset) == (lod, 0, 0, start) and count % 3 == 0, "bad submesh")
        counts.append(count // 3)
        start += count
    verts = np.frombuffer(stream.read(nv * 48), "<f4").reshape(nv, 12)
    idx = np.frombuffer(stream.read(ni * 4), "<u4")
    require(len(idx) == start == ni and idx.max() < nv and not stream.read(1), "bad index range or EOF")
    return counts, verts, idx


def region_mask(tris, weights):
    """Bake a soft anatomical gate through the final LOD0 UVs (PNG row order)."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter

    img = Image.new("L", (SIZE, SIZE))
    draw = ImageDraw.Draw(img)
    coords = np.rint(tris[:, :, 10:12] * SIZE - .5).astype(int).reshape(-1, 6)
    for tri, weight in zip(coords, weights):
        draw.polygon(tri.tolist(), fill=round(float(weight) * 255))
    img = img.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(.8))
    return np.asarray(img, dtype=np.float32) / 255


def material_maps(slug, tris):
    import numpy as np
    from PIL import Image

    doc, blob = read_glb(SOURCE / f"{slug}.glb")
    mat, = doc["materials"]
    pbr = mat["pbrMetallicRoughness"]

    def source_map(ref):
        with Image.open(io.BytesIO(image_blob(doc, blob, ref["index"]))) as im:
            return im.convert("RGB").resize((SIZE, SIZE), Image.Resampling.LANCZOS)

    albedo = source_map(pbr["baseColorTexture"])
    rgb = np.asarray(albedo, dtype=np.float32) / 255
    r, g, b = rgb.transpose(2, 0, 1)
    lum = .2126*r + .7152*g + .0722*b
    packed = np.asarray(source_map(pbr["metallicRoughnessTexture"]), dtype=np.float32) / 255
    normal = np.asarray(source_map(mat["normalTexture"]), dtype=np.float32) / 127.5 - 1
    normal[normal[..., 2] <= 0] = [0, 0, 1]
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)

    def image(pixels):
        return Image.fromarray(np.uint8(np.clip(pixels * 255 + .5, 0, 255)))

    spec = ASSETS[slug]
    lo, hi = spec.roughness
    rough = lo + (hi-lo) * (.72 * packed[..., 1] + .28 * lum)
    metal = np.zeros_like(lum)
    amber = smooth(.04, .17, r-g) * smooth(.09, .28, r-b)
    cyan = smooth(.008, .09, np.minimum(g, b)-r)
    if slug in ("black-smoker-chimney", "fissure-sulfide-mound", "sulfur-fissure-arch",
                "pompeii-sulfide-worm-colony"):
        # Brassy sulfides have a green component; exclude orange oxides, soft
        # worm crowns and bright elemental sulfur from the conductor response.
        pyrite = smooth(.055, .20, g-b) * (1 - smooth(.06, .18, r-g)) * smooth(.10, .32, lum)
        metal = .74 * pyrite * (1 - smooth(.52, .84, lum))
    if slug == "manganese-nodule-cluster":
        metal = .22 * smooth(.18, .48, lum)
    rough -= .055 * metal
    # Positions normalized to the shipping bounds: h=0 floor, front=1 nose.
    pos = tris[:, :, :3]
    low, high = pos.min(axis=(0, 1)), pos.max(axis=(0, 1))
    lateral, h, depth = ((pos.mean(axis=1) - low) / (high-low)).T
    front = 1-depth
    warm = cool = tissue = None
    if slug in ("black-smoker-chimney", "fissure-sulfide-mound"):
        # Select red-orange oxide, not broad yellow sulfide deposits.
        oxide = amber * smooth(.14, .36, (r-g) / np.maximum(.04, r))
        if slug == "black-smoker-chimney":
            gate = region_mask(tris, .20 + .80*smooth(.82, .95, h))
        else:
            gate = region_mask(tris, smooth(.10, .26, h))
        warm = gate * oxide
    elif slug == "euplectella-glass-sponge":
        tissue = region_mask(tris, smooth(.09, .21, h)) * smooth(.28, .64, lum)
        cool = tissue * region_mask(tris, smooth(.72, .95, h)) * .08
    elif slug == "stalked-chalice-glass-sponge":
        tissue = region_mask(tris, smooth(.40, .58, h)) * smooth(.28, .60, lum)
        cool = tissue * region_mask(tris, smooth(.90, .985, h)) * .27
    elif slug == "bioluminescent-sea-pen":
        fronds = region_mask(tris, smooth(.12, .29, h))
        warm = fronds * amber * smooth(.52, .91, r)**3 * .28
        cool = fronds * cyan
    elif slug == "riftia-tube-worm-cluster":
        tissue = region_mask(tris, smooth(.23, .40, h)) * smooth(.09, .28, r-g)
    elif slug == "abyssal-angler-predator":
        lure = region_mask(tris, smooth(.87, .92, front) * smooth(.65, .72, h)
                           * (1-smooth(.06, .09, abs(lateral-.5))))
        spots = region_mask(tris, smooth(.16, .21, front) * (1-smooth(.62, .67, front))
                            * smooth(.05, .08, abs(lateral-.5)))
        cool = np.maximum(lure * cyan, spots * smooth(.08, .17, np.minimum(g, b)-r)
                          * smooth(.35, .60, lum))
        warm = lure * smooth(.035, .14, r-b) * smooth(.36, .70, lum)
    elif slug == "abyssal-leviathan-eel":
        # Follow the measured curved light row; its distance from the median
        # plane narrows towards the tail. A fixed flank cutoff loses the cyan row.
        row = np.interp(front, [.05, .16, .29, .43, .56, .76, .81],
                        [.46, .47, .53, .60, .68, .72, .72])
        stripe = region_mask(tris, (1-smooth(.035, .08, abs(h-row)))
                             * (1-smooth(.78, .84, front)))
        warm = stripe * smooth(.028, .115, r-g) * smooth(.07, .19, r-b) * smooth(.21, .46, r)
        cool = stripe * smooth(.07, .17, np.minimum(g, b)-r) * smooth(.30, .55, lum)
    elif slug == "abyssal-dumbo-octopod":
        mantle = region_mask(tris, smooth(.44, .62, h))
        tissue = mantle * smooth(.24, .56, lum)
        warm = tissue * smooth(.17, .245, r-g) * smooth(.18, .31, r-b) * .08

    orm = [np.ones_like(lum), rough, metal]
    if tissue is not None:
        orm.append(tissue)
    maps = [albedo, image(normal * .5 + .5), image(np.stack(orm, axis=2))]
    if spec.emission:
        # At 2200 K, Planckian chromaticity in linear sRGB (peak red = 1).
        vent = slug in ("black-smoker-chimney", "fissure-sulfide-mound")
        hot_rgb = (1., .30447, .02843) if vent else (.86, .32, .035)
        linear = np.zeros_like(rgb)
        if warm is not None:
            linear += warm[..., None] * hot_rgb
        if cool is not None:
            linear += cool[..., None] * (.015, .72, .91)
        srgb = np.where(linear <= .0031308, 12.92 * linear, 1.055 * linear**(1/2.4) - .055)
        maps.append(image(srgb))
    return maps


def attach_material(slug, geometry, destination):
    """Replace the stock writer's single untextured material, keeping its mesh bytes."""
    raw = geometry.read_bytes()
    stream = io.BytesIO(raw)
    _, textures, nv, ni = read_geometry(stream)
    prefix = bytearray(raw[:stream.tell()])
    require(textures == 0, "expected geometry-only input")
    mat = unpack(stream, "12f2I4iI")
    stream.read(mat[-1])
    start = stream.tell()
    counts, verts, idx = geometry_arrays(stream, nv, ni)
    tris = verts[idx[:3*counts[0]].reshape(-1, 3)]
    maps = material_maps(slug, tris)
    struct.pack_into("<I", prefix, 8 + 5 * 4, len(maps))
    emission = 1. if len(maps) == 4 else 0.
    name = slug.encode()
    with destination.open("wb") as out:
        out.write(prefix)
        out.write(struct.pack("<12f2I4iI", 1, 1, 1, 1, 1, 1, emission, emission, emission,
                              1, 1, .5, 0, 0, 0, 1, 2, 3 if emission else -1, len(name)))
        out.write(name)
        for i, im in enumerate(maps):
            png = io.BytesIO()
            im.save(png, format="PNG")
            out.write(struct.pack("<5I", *im.size, len(im.getbands()), i in (0, 3), png.tell()))
            out.write(png.getbuffer())
        out.write(memoryview(raw)[start:])


def inspect(slug, path):
    import numpy as np
    from PIL import Image

    spec = ASSETS[slug]
    raw = path.read_bytes()
    stream = io.BytesIO(raw)
    bounds, textures, nv, ni = read_geometry(stream)
    low, high, center = np.array(bounds[:9]).reshape(3, 3)
    dims = high - low
    require(np.isclose(dims["XYZ".index(spec.axis)], spec.metres, atol=1e-5), "wrong size")
    require(np.allclose((high + low) / 2, center, atol=1e-5)
            and np.isclose(np.linalg.norm(dims) / 2, bounds[-1]), "bad culling bounds")
    require(np.allclose(center[[0, 2]], 0, atol=1e-5)
            and abs(center[1] if spec.swimmer else low[1]) < 1e-5, "bad pivot")
    mat = unpack(stream, "12f2I4iI")
    require(stream.read(mat[-1]).decode() == slug, "wrong material")
    require(textures == 3 + bool(spec.emission) and mat[14:18] == (0, 1, 2, 3 if spec.emission else -1),
            "bad texture bindings")
    require(mat[:6] == (1.,)*6 and mat[6:9] == (float(bool(spec.emission)),)*3
            and mat[9:14] == (1., 1., .5, 0, 0), "bad material factors")
    masks = {}
    for i in range(textures):
        w, h, channels, srgb, size = unpack(stream, "5I")
        im = Image.open(io.BytesIO(stream.read(size)))
        require(im.format == "PNG" and im.size == (w, h) == (SIZE, SIZE)
                and len(im.getbands()) == channels == (4 if i == 2 and spec.sss else 3)
                and srgb == (i in (0, 3)), "bad embedded map")
        pixels = np.asarray(im)
        if i == 1:
            normals = pixels.astype(np.float32) / 127.5 - 1
            require(np.allclose(np.linalg.norm(normals, axis=2), 1., atol=.008), "invalid tangent normal map")
        if i == 2:
            rough = pixels[..., 1]
            require(rough.std() > 1 and rough.min() >= (spec.roughness[0]-.06)*255
                    and rough.max() <= spec.roughness[1]*255+1, "wrong roughness band")
            if spec.sss:
                masks["SSS"] = pixels[..., 3]
        if i == 3:
            masks["emission"] = pixels.max(axis=2)
    counts, verts, idx = geometry_arrays(stream, nv, ni)
    require(np.isfinite(verts).all() and np.allclose(np.linalg.norm(verts[:, 3:6], axis=1), 1, atol=.001)
            and np.allclose(np.linalg.norm(verts[:, 6:9], axis=1), 1, atol=.001)
            and np.allclose((verts[:, 3:6] * verts[:, 6:9]).sum(axis=1), 0, atol=.001)
            and np.all(abs(verts[:, 9]) == 1), "invalid tangent frame")
    require(np.ptp(verts[:, 10:12], axis=0).min() > .8, "missing UV range")
    start = 0
    for lod, (target, count) in enumerate(zip(spec.lods, counts)):
        require(target-2 <= count <= target, f"LOD {lod} outside budget ({count})")
        tris = verts[idx[start:start + 3*count].reshape(-1, 3)]
        start += 3*count
        pos = tris[:, :, :3].astype(np.float64)
        require(np.allclose(pos.min(axis=(0, 1)), low, atol=2e-6)
                and np.allclose(pos.max(axis=(0, 1)), high, atol=2e-6), "LOD bounds changed")
        area = np.cross(pos[:, 1]-pos[:, 0], pos[:, 2]-pos[:, 0])
        require((area * pos[:, 0]).sum() > 0, f"inverted LOD {lod}")
        require(np.all(np.linalg.norm(area, axis=1) > 0), f"collapsed triangle in LOD {lod}")
        # The writer splits shading vertices at UV and tangent seams. Compare
        # positions to recover geometric edges; each must have two opposite uses.
        _, welded = np.unique(pos.reshape(-1, 3), axis=0, return_inverse=True)
        faces = welded.reshape(-1, 3)
        edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        forward = edges[edges[:, 0] < edges[:, 1]]
        backward = edges[edges[:, 0] > edges[:, 1], ::-1]
        unique, uses = np.unique(forward, axis=0, return_counts=True)
        require(np.all(uses == 1) and len(unique) == len(backward)
                and np.array_equal(unique, np.unique(backward, axis=0)), f"nonmanifold or flipped LOD {lod}")
        if lod == 0:
            uv = np.clip((tris[:, :, 10:12].mean(axis=1) * SIZE).astype(int), 0, SIZE-1)
            for label, mask in masks.items():
                samples = mask[uv[:, 1], uv[:, 0]]
                require(samples.max() > 20 and (samples == 0).mean() > .05,
                        f"{slug}: missing or unlocalized {label} on LOD0")
    source = SOURCE / f"{slug}.glb"
    strip = SOURCE / "previews" / f"{slug}-turntable.png"
    with Image.open(strip) as im:
        require(im.format == "PNG" and im.size == (1920, 480), "bad QA strip")
        im.verify()
    return {
        "slug": slug, "source_glb": str(source.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "cooked": str((COOKED / path.name).relative_to(ROOT)),
        "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
        "lod_triangles": counts, "dimensions_xyz_m": dims.tolist(),
        "scale_reference": {"axis": spec.axis, "metres": spec.metres},
        "pivot": "swim-centered" if spec.swimmer else "bottom-center",
        "forward_axis": "-Z", "up_axis": "+Y",
        "roughness_range": [round(int(rough.min()) / 255, 4), round(int(rough.max()) / 255, 4)],
        "emissive": spec.emission or None,
        "sss": {"channel": "ORM.a", "region": spec.sss} if spec.sss else None,
        "turntable": str(strip.relative_to(ROOT)), "turntable_sha256": hashlib.sha256(strip.read_bytes()).hexdigest(),
        "qa": spec.qa,
    }


def blender(script, *args):
    # Parallel normal/tangent accumulation can change the low bits between
    # otherwise identical builds. Pin geometry evaluation for stable packages.
    subprocess.run([BLENDER, "-b", "--factory-startup", "-t", "1", "--python-exit-code", "1",
                    "-P", str(script), "--", *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="Verify every installed package and the manifest")
    args = parser.parse_args()
    manifest = COOKED / "manifest.json"
    work = ROOT / "out/abyssal-vents-cook"
    work.mkdir(parents=True, exist_ok=True)
    with (work / "cook.lock").open("a") as lock, tempfile.TemporaryDirectory(dir=work) as tmp:
        fcntl.flock(lock, fcntl.LOCK_SH if args.validate else fcntl.LOCK_EX)
        stage = Path(tmp)
        records = []
        for slug, spec in ASSETS.items():
            path = (COOKED if args.validate else stage) / f"{slug}.pbrbin"
            if not args.validate:
                blender(Path(__file__).resolve(), slug, stage)
                geom = stage / "geometry.pbrbin"
                blender(ROOT / "scripts/cook_glb.py", stage / f"{slug}.blend", "-o", geom,
                        "--merge-parts", "--no-ground-align", "--match-lod-bounds", "--lods",
                        f"0,{spec.lods[1]},{spec.lods[2]}")
                attach_material(slug, geom, path)
            records.append(inspect(slug, path))
            print(f"Verified {slug}: {records[-1]['lod_triangles']}", flush=True)
        payload = json.dumps({"format": "CWEPBR1", "version": 1, "units": "metres",
                              "blender": "5.3.0", "texture_size": SIZE,
                              "sss_encoding": "Linear mask in ORM alpha where specified; reserved for biome shading.",
                              "assets": records}, indent=2) + "\n"
        if args.validate:
            require(manifest.read_text() == payload, "manifest differs from the installed assets")
        else:
            COOKED.mkdir(parents=True, exist_ok=True)
            for slug in ASSETS:
                os.replace(stage / f"{slug}.pbrbin", COOKED / f"{slug}.pbrbin")
            (stage / manifest.name).write_text(payload)
            os.replace(stage / manifest.name, manifest)
    print(f"Validated {len(records)} packages and {len(records)*3} LODs.")


if __name__ == "__main__":
    if "--" in sys.argv:
        slug, folder = sys.argv[sys.argv.index("--")+1:]
        prepare_geometry(slug, Path(folder))
    else:
        main()
