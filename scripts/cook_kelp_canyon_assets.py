#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["numpy==2.5.5", "pillow==13.0.0"]
# ///
"""Cook all kelp and shelf-canyon specimens with Blender 5.3.0 and the engine's stock LOD writer.

    uv run scripts/cook_kelp_canyon_assets.py
    uv run scripts/cook_kelp_canyon_assets.py --validate

Inputs are the original GLBs and reviewed source strips. Keep the original UVs,
delit pigment and tangent-space relief. Calibrate 2K material maps separately
from geometry so the optional linear SSS mask survives in the unused ORM alpha.
The current prop shader reads ORM.rgb. SSS is reserved for the biome shader.
Validation uses a C++17 compiler and libpng development headers.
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

BASE = ROOT / "assets/kelp-canyon"
SOURCE = BASE / "tripo"
COOKED = BASE / "cooked"
BLENDER = "/usr/local/bin/blender"
SIZE = 2048


@dataclass(frozen=True)
class Specimen:
    axis: str  # Engine dimension used to set world scale.
    metres: float
    pivot: str
    lods: tuple[int, int, int]
    roughness: tuple[float, float]
    qa: str
    emission: str = ""
    sss: str = ""


GROUND = "bottom-center"
WALL = "rear-center (maxZ=0)"
SWIM = "swim-centered"
STIPE = "basal stipe socket (minY=0)"
LANDMARK = (36000, 15000, 4500)
HERO = (26000, 10500, 3200)
COLONY = (22000, 8500, 2400)
ASSETS = {
    "canyon-basalt-overhang-ledge": Specimen("Y", 12., WALL, LANDMARK, (.29, .64),
        "Cantilever and chalk band are continuous. Removed ten small loose or buried islands from the basalt."),
    "sea-cave-basalt-arch": Specimen("Y", 14., GROUND, LANDMARK, (.29, .64),
        "Passage opens between fluted piers. Removed one tiny island at the foot."),
    "urchin-shell-rubble-mound": Specimen("X", 1.8, GROUND, COLONY, (.32, .67),
        "Fluted tests and ribbed bivalves form one mound on the basalt foot."),
    "giant-kelp-holdfast-anchor": Specimen("Y", 2.4, GROUND, (26000, 10500, 4400), (.25, .55),
        "Root cables grip the boulder. Removed four small islands between the cables and rock."),
    "kelp-pneumatocyst-pod-cluster": Specimen("Y", .65, STIPE, (18000, 7000, 1800), (.19, .43),
        "Amber floats join the forked stipe above its basal attachment.",
        "Faint amber light at the apical rims.", "Amber bladder tissue above the stalk forks."),
    "giant-chimney-barrel-sponge": Specimen("Y", 2.2, GROUND, HERO, (.40, .72),
        "Corrugated barrel and smaller tube mouths remain open. Removed one loose island at the base."),
    "wall-tube-sponge-colony": Specimen("Y", 1.6, WALL, HERO, (.39, .69),
        "Curved hollow tubes project from a vertical rock backing."),
    "cliff-barnacle-bivalve-cluster": Specimen("Y", 1.1, WALL, COLONY, (.27, .67),
        "Chalky barnacle mouths and dark ribbed bivalves stand proud of the mount."),
    "twilight-gorgonian-coral-fan": Specimen("Y", 2.1, GROUND, (32000, 14000, 4800), (.36, .62),
        "Thin woody tips connect to the central fan and mineral foot."),
    "deep-vase-sponge-cluster": Specimen("Y", 1.35, GROUND, COLONY, (.40, .70),
        "Pleated cup walls and four flared openings remain distinct."),
    "biolum-crevice-polyp-crust": Specimen("Y", .9, WALL, (22000, 9500, 5000), (.26, .62),
        "Cyan polyps follow the crevice. The ochre cups and rear rock stay dark.",
        "Subtle cyan-teal emission on polyp tissue.", "Translucent cyan polyps."),
    "calcified-tubeworm-rock-shelf": Specimen("Y", 1.4, WALL, HERO, (.31, .66),
        "White tubes curl over the cantilever. The slab presents a plain rock back."),
    "kelp-leaf-ambush-predator": Specimen("Z", 1.45, SWIM, HERO, (.22, .47),
        "Lobed crests and caudal fin remain distinct. Removed two tiny islands near the tail."),
    "canyon-eel-prowler": Specimen("Z", 3.6, SWIM, HERO, (.20, .44),
        "Source has a short, blunt rear profile. Applied the card's 1.4x longitudinal stretch and kept the continuous crest.",
        "Faint teal lateral pores along both flanks."),
    "benthic-spider-crab": Specimen("X", 1.15, GROUND, (30000, 13500, 4200), (.32, .62),
        "Three pairs of walking legs and two pincers. Six feet seated. The card specifies eight walking legs."),
    "twilight-kelp-ray": Specimen("X", 2.8, SWIM, HERO, (.22, .45),
        "Level pectoral wings, sensory barbels and caudal rudder. Added fine dermal relief to the smooth scan."),
}

# Normalized LOD0 positions of terminal collars, measured on the scanned stipe.
POD_RIMS = ((.55, .988, .41), (.29, .878, .73), (.20, .782, .22),
            (.93, .75, .36), (.70, .78, .74), (.061, .585, .51), (.94, .585, .71))

# Sorted welded vertex counts of secondary islands measured in the reviewed scans.
ISLANDS = {
    "canyon-basalt-overhang-ledge": [4, 6, 7, 23, 24, 25, 32, 50, 82, 127],
    "sea-cave-basalt-arch": [4],
    "giant-kelp-holdfast-anchor": [4, 4, 5, 5],
    "giant-chimney-barrel-sponge": [30],
    "kelp-leaf-ambush-predator": [4, 5],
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
    detached = sorted(groups, key=len)[:-1]
    require([len(g) for g in detached] == ISLANDS.get(slug, []),
            f"{slug}: detached components differ from reviewed source")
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
    # Tripo +X becomes Blender +Y, which the package writer exports as -Z.
    if slug == "canyon-eel-prowler":
        mesh.transform(Matrix.Diagonal(Vector((1.4, 1., 1., 1.))))
    mesh.transform(Matrix.Rotation(math.pi / 2, 4, "Z"))
    points = np.array([v.co[:] for v in mesh.vertices])
    low, high = points.min(axis=0), points.max(axis=0)
    anchor = (low + high) * .5
    if spec.pivot == WALL:
        anchor[1] = low[1]  # Cliff surface at engine Z=0; the visible face projects toward -Z.
    elif spec.pivot != SWIM:
        anchor[2] = low[2]
    if spec.pivot == STIPE:
        # Seat the stalk itself; the crown can overhang its attachment.
        basal = points[points[:, 2] < low[2] + .045 * (high[2] - low[2])]
        anchor[:2] = (basal.min(axis=0)[:2] + basal.max(axis=0)[:2]) * .5
    scale = spec.metres / (high - low)["XZY".index(spec.axis)]
    mesh.transform(Matrix.Scale(scale, 4) @ Matrix.Translation(-Vector(anchor)))
    if slug == "benthic-spider-crab":
        from cook_glb import seat_feet
        stations = [(x-anchor[1])*scale for x in (-.29, -.095, .16)]
        obj["cwe_foot_stations_y"] = stations
        seat_feet(mesh, stations)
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
    require(part[4:10] == bounds[:6], "incorrect part bounds")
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
    cyan = smooth(.035, .17, np.minimum(g, b)-r) * smooth(.18, .47, g)
    pos = tris[:, :, :3]
    low, high = pos.min(axis=(0, 1)), pos.max(axis=(0, 1))
    lateral, height, depth = ((pos.mean(axis=1) - low) / (high-low)).T
    mask = tissue = None
    if slug == "biolum-crevice-polyp-crust":
        tissue = cyan
        rough = rough*(1-cyan) + (.26 + .12*packed[..., 1])*cyan
        mask = cyan * smooth(.26, .72, g)
        radiance = (.004, .105, .087)
    elif slug == "kelp-pneumatocyst-pod-cluster":
        # Isolate each apical collar from overlapping pods in depth.
        amber = smooth(.06, .22, r-b) * smooth(.17, .43, r)
        tissue = region_mask(tris, smooth(.20, .42, height)) * amber
        collars = np.zeros_like(height)
        for x, y, z in POD_RIMS:
            radius = np.sqrt(((lateral-x)/.085)**2 + ((height-y)/.033)**2 + ((depth-z)/.21)**2)
            collars = np.maximum(collars, 1-smooth(.4, 1.3, radius))
        mask = region_mask(tris, collars) * tissue
        radiance = (.105, .046, .007)
    elif slug == "canyon-eel-prowler":
        # The punctate markings are brighter than the surrounding indigo skin.
        # A bilateral gate excludes dorsal highlights, jaw and ventral fins.
        pore_height = np.interp(depth, [.34, .45, .57, .62, .75, .90],
                                      [.64, .57, .50, .474, .473, .454])
        flank = smooth(.04, .10, abs(lateral-.5)) * smooth(.32, .365, depth)
        flank *= (1-smooth(.90, .93, depth)) * (1-smooth(.023, .05, abs(height-pore_height)))
        mask = region_mask(tris, flank) * smooth(.32, .60, lum)
        radiance = (.009, .125, .14)
    elif slug == "cliff-barnacle-bivalve-cluster":
        shell = smooth(.05, .23, lum) * (1-smooth(.25, .46, lum))
        rough -= .055*shell
        rough = np.maximum(rough, spec.roughness[0])
    elif slug == "twilight-kelp-ray":
        # Non-repeating dermal microrelief beneath the scanned macro normal.
        grain = np.random.default_rng(627).normal(0., .027, lum.shape).astype(np.float32)
        dy, dx = np.gradient(grain)
        normal[..., 0] -= dx
        normal[..., 1] += dy
        normal /= np.linalg.norm(normal, axis=2, keepdims=True)

    orm = [np.ones_like(lum), rough, np.zeros_like(lum)]
    if tissue is not None:
        orm.append(tissue)
    maps = [albedo, image(normal * .5 + .5), image(np.stack(orm, axis=2))]
    if mask is not None:
        linear = mask[..., None] * radiance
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
    if spec.pivot == SWIM:
        origin = center
    elif spec.pivot == WALL:
        origin = [center[0], center[1], high[2]]
    elif spec.pivot == STIPE:
        origin = [low[1]]  # Basal socket X/Z checked on the indexed surface below.
    else:
        origin = [center[0], low[1], center[2]]
    require(np.allclose(origin, 0, atol=1e-5), "bad pivot")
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
            require(rough.std() > 1 and rough.min() >= spec.roughness[0]*255-1
                    and rough.max() <= spec.roughness[1]*255+1, "wrong roughness band")
            require(pixels[..., 0].min() == 255 and pixels[..., 2].max() == 0, "invalid dielectric ORM")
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
        if slug == "benthic-spider-crab":
            feet = pos.reshape(-1, 3)
            for front_min, front_max in ((0., .33), (.33, .69), (.69, 1.01)):
                front = (high[2]-feet[:, 2])/dims[2]
                leg_pair = feet[(front >= front_min) & (front < front_max)]
                for side in (-1, 1):
                    sole = leg_pair[side*leg_pair[:, 0] > .05*dims[0], 1]
                    require(len(sole) and abs(sole.min()) < 2e-5, f"floating crab foot in LOD {lod}")
        if lod == 0 and spec.pivot == STIPE:
            basal = pos.reshape(-1, 3)
            basal = basal[basal[:, 1] < low[1] + .045*dims[1]]
            require(np.allclose((basal.min(0) + basal.max(0))[[0, 2]], 0, atol=1e-5), "off-center stipe")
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
        "lod_triangles": counts, "dimensions_xyz_m": [round(float(x), 6) for x in dims],
        "scale_reference": {"axis": spec.axis, "metres": spec.metres},
        "pivot": spec.pivot,
        "bounds_xyz_m": {"low": low.round(6).tolist(), "high": high.round(6).tolist()},
        "removed_islands": len(ISLANDS.get(slug, [])),
        "forward_axis": "-Z", "up_axis": "+Y",
        "roughness_range": [round(int(rough.min()) / 255, 4), round(int(rough.max()) / 255, 4)],
        "emissive": spec.emission or None,
        "sss": {"channel": "ORM.a", "region": spec.sss} if spec.sss else None,
        "turntable": str(strip.relative_to(ROOT)), "turntable_sha256": hashlib.sha256(strip.read_bytes()).hexdigest(),
        "qa": spec.qa,
    }


def blender(script, *args):
    # Blender 5.3 sums collapsed UVs in worker-dependent order. A single
    # evaluation CPU makes the packages byte-reproducible while retaining the
    # requested six-thread Blender setting. Choose a CPU from the caller’s affinity mask.
    core = str(min(os.sched_getaffinity(0)))
    subprocess.run(["taskset", "-c", core, BLENDER, "-b", "--factory-startup", "-t", "6", "--python-exit-code", "1",
                    "-P", str(script), "--", *map(str, args)], check=True)


def verify_native_loader(stage, packages):
    """Exercise the production C++ reader and libpng decoder without a GL context."""
    probe = stage / "check_packages"
    source = r"""
#include "pbr_asset.hpp"
#include <iostream>
int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const auto pkg = pbr_asset::Package::load(argv[i]);
        if (pkg.lods.size() != 3) return 1;
        for (const auto& texture : pkg.textures) {
            uint32_t w{}, h{};
            const auto rgba = pbr_asset::decodePngRgba(texture.pngBytes, w, h);
            if (w != texture.width || h != texture.height || rgba.size() != size_t(w)*h*4) {
                std::cerr << argv[i] << " has an invalid embedded texture\n";
                return 1;
            }
        }
    }
}
"""
    subprocess.run(["c++", "-std=c++17", "-O2", "-I", str(ROOT / "runtime"), "-x", "c++",
                    "-", "-o", str(probe), "-lpng"], input=source, text=True, check=True)
    subprocess.run([str(probe), *map(str, packages)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="Verify every installed package and the manifest")
    args = parser.parse_args()
    manifest = COOKED / "manifest.json"
    work = ROOT / "out/kelp-canyon-cook"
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
        package_dir = COOKED if args.validate else stage
        verify_native_loader(stage, [package_dir / f"{slug}.pbrbin" for slug in ASSETS])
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
