#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["numpy==2.5.5", "pillow==13.0.0"]
# ///
"""Build the Northern Seasonal Woodland CWEPBR1 packages.

Run `uv run scripts/cook_woodland_assets.py` to cook the catalog. Pass specimen
slugs to recook selected entries, or use `--validate` to verify the installed
geometry, maps and manifest. Add a new
specimen to ASSETS after reviewing its source turntable and welded islands.
For a new surface (e.g. fauna), set finish=(roughness_min, roughness_max,
normal_strength) on the entry to retain its original delit pigment.
Physical dimensions are authored in engine-space metres (+Y up, -Z forward).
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
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cook_abyssal_vents_assets import blender as original_woodland_blender
from cook_abyssal_vents_assets import geometry_arrays, read_geometry, require, unpack
from cook_highlands_assets import FINISH, blender as pinned_blender
from cook_underwater_assets import ROOT, image_blob, read_glb, smooth

BASE = ROOT / "assets/woodland"
SIZE = 2048


@dataclass(frozen=True)
class Specimen:
    axis: str
    metres: float
    lods: tuple[int, int, int]
    surface: str
    # Welded vertex counts identify the loose pieces reviewed on this scan.
    reconnect: tuple[int, ...] = ()
    discard: tuple[int, ...] = ()
    finish: tuple[float, float, float] | None = None
    # Paired supports along the centered source scan's forward axis, before scaling.
    foot_stations: tuple[float, ...] = ()


ORIGINAL_WOODLAND = {
    "amber-bell-chanterelle-cluster": Specimen("Y", .36, (22000, 9000, 2700), "chanterelle"),
    "autumn-pleated-rosette-clump": Specimen("X", .88, (22000, 9000, 2900), "rosette"),
    "boreal-sword-fern-crown": Specimen("Y", .85, (36000, 17000, 11000), "fern", (97,)),
    "crimson-berry-bramble-shrub": Specimen("Y", 1.65, (34000, 16000, 10500), "bramble", (122, 223), (4, 29, 35)),
    "frost-lichen-heath-cushion": Specimen("X", .95, (26000, 13000, 8500), "heath", (), (40,)),
    "highland-resinous-conifer": Specimen("Y", 13., (42000, 18000, 6500), "conifer",
                                        (182, 339, 374, 383, 408, 461, 639)),
    "mossy-erratic-boulder": Specimen("Y", 2.2, (26000, 10500, 3000), "erratic"),
    "northern-fluted-timber-tree": Specimen("Y", 16., (42000, 18000, 6200), "timber", (344,)),
    "shattered-timber-stump": Specimen("Y", 3.1, (28000, 11500, 3500), "timber"),
    "speckled-puffball-colony": Specimen("X", .48, (22000, 9000, 2800), "puffball"),
    "tiered-shelf-polypore-cluster": Specimen("Y", .74, (23000, 9400, 2800), "polypore"),
    "woodland-hollow-nurse-log": Specimen("Z", 5.6, (32000, 13500, 4200), "timber", (), (21,)),
}

ASSETS = {
    **ORIGINAL_WOODLAND,
    "bark-climber-omnivore": Specimen("Z", 1.15, (32000, 22000, 15000), "fur",
                                     finish=FINISH["fur"], foot_stations=(-.20, .20)),
    "crested-forager-bird": Specimen("Y", .55, (32000, 13500, 4300), "feathers",
                                    finish=FINISH["feathers"], foot_stations=(0.,)),
    "crested-woodland-browser": Specimen("Y", 1.95, (32000, 13500, 4300), "fur",
                                        finish=FINISH["fur"], foot_stations=(-.20, .20)),
    "woodland-spore-beetle": Specimen("Z", .32, (28000, 16000, 9000), "scutes",
                                     reconnect=(154,), finish=FINISH["scutes"],
                                     foot_stations=(-.30, .0, .30)),
}


def components(bm):
    groups = []
    for vertex in bm.verts:
        vertex.tag = False
    for vertex in bm.verts:
        if vertex.tag:
            continue
        group = [vertex]
        vertex.tag = True
        for member in group:
            for edge in member.link_edges:
                other = edge.other_vert(member)
                if not other.tag:
                    other.tag = True
                    group.append(other)
        groups.append(group)
    return sorted(groups, key=len)


def reconnect(bm, body, island):
    """Close the gap with a six-triangle stalk between facing source triangles."""
    from mathutils.bvhtree import BVHTree

    body_faces = sorted({f for v in body for f in v.link_faces}, key=lambda f: f.index)
    tree = BVHTree.FromPolygons([v.co for v in bm.verts],
                                [[v.index for v in f.verts] for f in body_faces], all_triangles=True)
    best = math.inf
    pair = None
    for face in sorted({f for v in island for f in v.link_faces}, key=lambda f: f.index):
        center = face.calc_center_median()
        point, normal, index, distance = tree.find_nearest(center)
        direction = center - point
        if distance < best and normal.dot(direction) > 0 and face.normal.dot(direction) < 0:
            best, pair = distance, (body_faces[index], face)
    require(pair is not None, "No facing attachment surfaces")
    base_face, tip_face = pair
    base = list(base_face.verts)
    reverse = list(reversed(tip_face.verts))
    rings = [reverse[i:] + reverse[:i] for i in range(3)]
    tip = min(rings, key=lambda ring: sum((a.co-b.co).length_squared for a, b in zip(base, ring)))
    # Sample the same little patch of bark/stem at the joint; leave all
    # existing atlas coordinates on the cone, leaf or berry untouched.
    layer = bm.loops.layers.uv.active
    uv = {loop.vert: loop[layer].uv.copy() for loop in base_face.loops}
    mid = sum(uv.values(), next(iter(uv.values())) * 0) / 3
    for a, b in zip(base, tip):
        uv[b] = mid.lerp(uv[a], .55)
    bm.faces.remove(base_face)
    bm.faces.remove(tip_face)
    for i in range(3):
        j = (i + 1) % 3
        for triangle in ((base[i], base[j], tip[j]), (base[i], tip[j], tip[i])):
            face = bm.faces.new(triangle)
            face.smooth = True
            for loop in face.loops:
                loop[layer].uv = uv[loop.vert]


def prepare_geometry(source, spec, folder):
    import bmesh
    import bpy
    import numpy as np
    from mathutils import Matrix, Vector
    from cook_glb import seat_feet

    require(bpy.app.version == (5, 3, 0), "Requires Blender 5.3.0")
    slug = source.stem
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(source))
    obj, = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    mesh = obj.data
    mesh.transform(obj.matrix_world)
    obj.parent = None
    obj.matrix_world = Matrix.Identity(4)
    mesh.materials.clear()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-6)
    groups = components(bm)
    body = groups.pop()
    require([len(g) for g in groups] == sorted(spec.reconnect + spec.discard),
            f"{slug}: source islands changed; review source turntable")
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    for group in groups:
        if len(group) in spec.discard:
            bmesh.ops.delete(bm, geom=group, context="VERTS")
        else:
            bm.verts.index_update()
            bm.faces.index_update()
            bm.normal_update()
            reconnect(bm, body, group)
    require(len(components(bm)) == 1 and all(v.is_manifold for v in bm.verts)
            and all(e.is_contiguous for e in bm.edges) and bm.calc_volume(signed=True) > 0
            and all(f.calc_area() > 0 for f in bm.faces), f"{slug}: invalid repaired surface")
    bm.to_mesh(mesh)
    bm.free()
    bpy.context.view_layer.objects.active = obj
    dec = obj.modifiers.new("Close LOD", "DECIMATE")
    dec.ratio = spec.lods[0] / len(mesh.polygons)
    dec.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=dec.name)
    mesh = obj.data
    mesh.transform(Matrix.Rotation(math.pi / 2, 4, "Z"))
    points = np.array([v.co[:] for v in mesh.vertices])
    low, high = points.min(axis=0), points.max(axis=0)
    anchor = (low + high) * .5
    anchor[2] = low[2]
    scale = spec.metres / (high-low)["XZY".index(spec.axis)]
    mesh.transform(Matrix.Scale(scale, 4) @ Matrix.Translation(-Vector(anchor)))
    if spec.foot_stations:
        stations = [y * scale for y in spec.foot_stations]
        obj["cwe_foot_stations_y"] = stations
        seat_feet(mesh, stations)
    mesh.update()
    bpy.data.orphans_purge(do_recursive=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / f"{slug}.blend"))


def material_maps(source, spec):
    import numpy as np
    from PIL import Image

    doc, buf = read_glb(source)
    mat, = doc["materials"]
    pbr = mat["pbrMetallicRoughness"]

    def read(binding):
        with Image.open(io.BytesIO(image_blob(doc, buf, binding["index"]))) as image:
            rgb = image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.LANCZOS)
            return np.asarray(rgb, dtype=np.float32) / 255

    rgb = read(pbr["baseColorTexture"])
    texture = read(pbr["metallicRoughnessTexture"])[..., 1]
    normal = read(mat["normalTexture"]) * 2 - 1
    normal[normal[..., 2] <= 0] = (0, 0, 1)
    r, g, b = rgb.transpose(2, 0, 1)
    lum = .2126*r + .7152*g + .0722*b
    # Olive scan moss has yellow in the red channel. Restrict by both
    # hue and saturation so amber bark and neutral quartz keep their pigment.
    moss = smooth(.015, .09, g-b) * (1 - smooth(.005, .075, r-g))
    warm = smooth(.025, .14, r-g) * smooth(.065, .20, r-b)
    pale = smooth(.27, .67, lum) * (1-smooth(.035, .13, rgb.max(2)-rgb.min(2)))
    surface = spec.surface
    rough = .67 + .19*texture
    strength = np.ones_like(lum)
    tint = np.ones_like(rgb)

    def glaze(mask, band, relief, pigment):
        nonlocal rough, strength, tint
        rough += mask * (band[0] + (band[1]-band[0])*texture - rough)
        strength += mask * (relief-strength)
        tint += mask[..., None] * (np.asarray(pigment, dtype=np.float32) - tint)

    custom = spec.finish
    if custom is not None:
        low, high, relief = custom
        require(0 < low < high <= 1 and relief > 0, "Invalid roughness or normal strength")
        rough = low + (high - low) * texture
        strength.fill(relief)
    elif surface in ("timber", "polypore", "heath"):
        glaze(pale, (.63, .85), .94, (1.015, 1.018, 1.025))
        glaze(warm, (.43, .68), .88, (1.035, 1.008, .965))
    elif surface == "erratic":
        glaze(1-pale, (.51, .78), 1.04, (.99, .99, .965))
        glaze(pale, (.35, .59), .72, (1.025, 1.022, 1.02))
    elif surface in ("chanterelle", "puffball"):
        band = (.29, .51) if surface == "chanterelle" else (.40, .63)
        glaze(np.maximum(warm, pale), band, .80, (1.018, 1.012, .99))
    elif surface == "bramble":
        berry = smooth(.026, .09, np.minimum(r,b)-g)
        glaze(warm, (.47, .72), .83, (1.02, .995, .985))
        glaze(berry, (.18, .35), .65, (1.025, .98, 1.045))
    elif surface == "conifer":
        needle = smooth(.03, .12, np.minimum(g,b)-r)
        glaze(needle, (.51, .76), .87, (.98, 1.015, 1.035))
        tint += (.045*needle*smooth(.16, .47, lum))[..., None]
        glaze(smooth(.035, .14, r-g), (.33, .55), .80, (1.02, 1., 1.005))
    elif surface == "rosette":
        glaze(warm, (.36, .59), .86, (1.02, 1.005, .98))
        glaze(smooth(.035, .11, b-g), (.62, .83), .90, (1.015, .995, 1.02))
    elif surface == "fern":
        glaze(moss, (.40, .68), .90, (.97, 1.025, 1.0))
        glaze(warm, (.47, .72), .87, (1.025, 1.005, .985))
    else:
        require(False, f"Unknown woodland surface {surface}")
    if custom is None and surface != "fern":
        glaze(moss, (.75, .92), 1.03, (.95, 1.045, 1.01))
    normal[..., :2] *= strength[..., None]
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    orm = np.stack([np.ones_like(lum), rough, np.zeros_like(lum)], axis=2)
    return [Image.fromarray(np.uint8(np.clip(a*255 + .5, 0, 255)))
            for a in (rgb*tint, normal*.5 + .5, orm)]


def attach_material(source, spec, geometry, path):
    raw = geometry.read_bytes()
    stream = io.BytesIO(raw)
    _, textures, nv, ni = read_geometry(stream)
    prefix = bytearray(raw[:stream.tell()])
    require(textures == 0, "Expected stock geometry-only package")
    material = unpack(stream, "12f2I4iI")
    stream.read(material[-1])
    start = stream.tell()
    geometry_arrays(stream, nv, ni)
    maps = material_maps(source, spec)
    struct.pack_into("<I", prefix, 28, len(maps))
    name = source.stem.encode()
    with path.open("wb") as out:
        out.write(prefix)
        out.write(struct.pack("<12f2I4iI", 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, .5,
                              0, 0, 0, 1, 2, -1, len(name)))
        out.write(name)
        for index, image in enumerate(maps):
            png = io.BytesIO()
            image.save(png, format="PNG")
            out.write(struct.pack("<5I", *image.size, 3, index == 0, png.tell()))
            out.write(png.getbuffer())
        out.write(memoryview(raw)[start:])


def verify_surface(pos):
    """Check the geometric surface after welding the writer's split UV vertices."""
    import numpy as np

    area = np.cross(pos[:, 1]-pos[:, 0], pos[:, 2]-pos[:, 0])
    require(np.all(np.linalg.norm(area, axis=1) > 0) and (area*pos[:, 0]).sum() > 0,
            "Zero-area face or inverted volume")
    points, ids = np.unique(pos.reshape(-1, 3), axis=0, return_inverse=True)
    faces = ids.reshape(-1, 3)
    tail = faces.ravel()
    head = np.roll(faces, -1, axis=1).ravel()
    key = tail * len(points) + head
    order = np.argsort(key)
    require(np.all(np.diff(key[order]) > 0), "Duplicate oriented half-edge")
    reversed_keys = head * len(points) + tail
    opposite = order[np.searchsorted(key[order], reversed_keys).clip(max=len(key)-1)]
    require(np.array_equal(key[opposite], reversed_keys), "Open or inconsistently wound edge")
    # Walk corners around their shared vertex. Each geometric vertex must have
    # exactly one fan; paired edges alone would miss two shells pinched at a point.
    rotation = opposite - opposite % 3 + (opposite + 1) % 3
    label = np.arange(len(tail))
    step = rotation
    for _ in range(len(tail).bit_length()):
        label = np.minimum(label, label[step])
        step = step[step]
    require(len(np.unique(label)) == len(points), "Nonmanifold vertex fan")
    neighbors = (opposite // 3).reshape(-1, 3).tolist()
    seen = {0}
    queue = [0]
    for face in queue:
        for neighbor in neighbors[face]:
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append(neighbor)
    require(len(seen) == len(faces), "Detached LOD island")


def inspect(base, slug, spec, path):
    import numpy as np
    from PIL import Image

    raw = path.read_bytes()
    stream = io.BytesIO(raw)
    bounds, textures, nv, ni = read_geometry(stream)
    low, high, center = np.array(bounds[:9]).reshape(3, 3)
    dims = high-low
    require(np.isclose(dims["XYZ".index(spec.axis)], spec.metres)
            and np.allclose((high+low)*.5, center, atol=1e-5)
            and np.isclose(np.linalg.norm(dims)*.5, bounds[9])
            and np.allclose([center[0], low[1], center[2]], 0, atol=1e-5), "Bad bounds or ground pivot")
    material = unpack(stream, "12f2I4iI")
    require(textures == 3 and material[:-1] == (1,1,1,1,1,1,0,0,0,1,1,.5,0,0,0,1,2,-1)
            and stream.read(material[-1]).decode() == slug, "Wrong material bindings")
    for index in range(textures):
        w, h, channels, srgb, n = unpack(stream, "5I")
        with Image.open(io.BytesIO(stream.read(n))) as image:
            require(image.format == "PNG" and image.mode == "RGB" and channels == 3
                    and image.size == (w,h) == (SIZE,SIZE) and srgb == (index == 0), "Bad map")
            pixels = np.asarray(image)
        if index == 1:
            normal = pixels.astype(np.float32)/127.5 - 1
            require(np.allclose(np.linalg.norm(normal, axis=2), 1, atol=.008), "Bad micro-normal")
        if index == 2:
            rough = pixels[..., 1]
            require(np.all(pixels[..., 0] == 255) and np.all(pixels[..., 2] == 0)
                    and 0 < rough.min() < rough.max() <= 255, "Bad dielectric ORM")
    counts, verts, idx = geometry_arrays(stream, nv, ni)
    n, t = verts[:, 3:6], verts[:, 6:9]
    require(np.isfinite(verts).all() and np.allclose(np.linalg.norm(n, axis=1), 1, atol=.001)
            and np.allclose(np.linalg.norm(t, axis=1), 1, atol=.001)
            and np.allclose((n*t).sum(axis=1), 0, atol=.001)
            and np.all(abs(verts[:, 9]) == 1), "Bad tangent frame")
    offset = 0
    for level, (count, target) in enumerate(zip(counts, spec.lods)):
        tris = verts[idx[offset:offset+count*3].reshape(-1, 3)]
        offset += count*3
        pos = tris[:, :, :3].astype(np.float64)
        require(target-2 <= count <= target and np.ptp(tris[:, :, 10:12], axis=(0,1)).min() > .8
                and np.allclose(pos.min(axis=(0,1)), low, atol=2e-6)
                and np.allclose(pos.max(axis=(0,1)), high, atol=2e-6), f"LOD {level}: bad budget, UVs or bounds")
        try:
            verify_surface(pos)
        except ValueError as error:
            raise ValueError(f"{slug} LOD {level}: {error}") from error
    source = base / "tripo" / f"{slug}.glb"
    strip = source.parent / "previews" / f"{slug}-turntable.png"
    with Image.open(strip) as image:
        require(image.format == "PNG" and image.size == (1920, 480), "Bad QA strip")
        image.verify()
    return {
        "slug": slug, "source_glb": str(source.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "turntable": str(strip.relative_to(ROOT)), "turntable_sha256": hashlib.sha256(strip.read_bytes()).hexdigest(),
        "cooked": str((base/"cooked"/path.name).relative_to(ROOT)), "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw), "lod_triangles": counts, "dimensions_xyz_m": dims.tolist(),
        "scale_reference": {"axis": spec.axis, "metres": spec.metres}, "pivot": "bottom-center",
        "up_axis": "+Y", "forward_axis": "-Z", "surface": spec.surface,
        "roughness_range": [round(int(rough.min())/255, 4), round(int(rough.max())/255, 4)],
        "islands_reconnected": list(spec.reconnect), "islands_removed": list(spec.discard),
    }


def run_catalog(base, assets, script):
    if "--" in sys.argv:
        slug, folder = sys.argv[sys.argv.index("--")+1:]
        prepare_geometry(base/"tripo"/f"{slug}.glb", assets[slug], Path(folder))
        return

    parser = argparse.ArgumentParser(description=f"Cook or verify the {base.name} CWEPBR1 catalog.")
    parser.add_argument("--validate", action="store_true", help="Validate installed packages without recooking")
    parser.add_argument("slugs", nargs="*", help="Recook selected specimens and verify the full catalog")
    args = parser.parse_args()
    unknown = set(args.slugs) - assets.keys()
    if unknown:
        parser.error(f"Unknown specimens: {sorted(unknown)}")
    if args.validate and args.slugs:
        parser.error("--validate checks the entire catalog")
    selected = set() if args.validate else set(args.slugs or assets)
    cooked = base / "cooked"
    work = ROOT / "out" / f"{base.name}-cook-qa" / "cook"
    work.mkdir(parents=True, exist_ok=True)
    with (work/"cook.lock").open("a") as lock, tempfile.TemporaryDirectory(dir=work) as folder:
        fcntl.flock(lock, fcntl.LOCK_SH if args.validate else fcntl.LOCK_EX)
        stage = Path(folder)
        records = []
        for slug, spec in assets.items():
            path = (stage if slug in selected else cooked) / f"{slug}.pbrbin"
            if slug in selected:
                # Original packages used Blender's single-thread evaluation. Changing
                # the thread count changes tangent bytes even with CPU affinity set.
                blender = original_woodland_blender if slug in ORIGINAL_WOODLAND else pinned_blender
                blender(script, slug, stage)
                geometry = stage / "geometry.pbrbin"
                blender(ROOT/"scripts/cook_glb.py", stage/f"{slug}.blend", "-o", geometry, "--merge-parts",
                        "--no-ground-align", "--match-lod-bounds", "--lods", f"0,{spec.lods[1]},{spec.lods[2]}")
                attach_material(base/"tripo"/f"{slug}.glb", spec, geometry, path)
            records.append(inspect(base, slug, spec, path))
            print(f"Verified {slug}: {records[-1]['lod_triangles']}", flush=True)
        manifest = json.dumps({"format": "CWEPBR1", "version": 1, "units": "metres", "blender": "5.3.0",
                               "texture_size": SIZE, "assets": records}, indent=2) + "\n"
        if args.validate:
            require((cooked/"manifest.json").read_text() == manifest, "Manifest differs from installed assets")
        else:
            cooked.mkdir(parents=True, exist_ok=True)
            (stage/"manifest.json").write_text(manifest)
            for name in [f"{slug}.pbrbin" for slug in assets if slug in selected] + ["manifest.json"]:
                os.replace(stage/name, cooked/name)
    print(f"Validated {len(records)} specimens and {len(records)*3} LODs.")


if __name__ == "__main__":
    run_catalog(BASE, ASSETS, Path(__file__).resolve())
