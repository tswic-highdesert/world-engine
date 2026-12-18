#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["numpy==2.5.5", "pillow==13.0.0"]
# ///
"""Cook the seventeen Highlands specimens, or verify the installed set with --validate.

Run with uv run scripts/cook_highlands_assets.py. The original scan UVs serve
all three LODs. Blender evaluates geometry on one core for repeatable tangents.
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
from cook_abyssal_vents_assets import geometry_arrays, read_geometry, require, unpack
from cook_underwater_assets import ROOT, image_blob, read_glb, smooth

SOURCE = ROOT / "assets/highlands/tripo"
COOKED = SOURCE.parent / "cooked"
WORK = ROOT / "out/highlands-cook-qa/cook"
SIZE = 2048


@dataclass(frozen=True)
class Specimen:
    axis: str
    metres: float
    lods: tuple
    finish: str
    qa: str


# Metres in engine coordinates. Fauna face -Z. Y is height, X is width.
CLIFF = (36000, 15000, 4800)
ROCK = (26000, 10500, 3300)
PLANT = (24000, 14000, 8000)
ANIMAL = (32000, 13500, 4300)
ASSETS = {
    "alpine-thermal-moss-hummock": Specimen("X", .54, PLANT, "moss",
        "Orange sporophytes rise from moss draped over rock. Removed one loose fragment."),
    "basalt-column-spire": Specimen("Y", 14., CLIFF, "basalt",
        "Snow caps and a pale mineral seam follow the stepped column faces."),
    "brine-bench-mineral-outcrop": Specimen("Y", 4.5, ROCK, "brine",
        "A pale drip crust joins the dark columns above ochre basal layers."),
    "crag-horn-grazer": Specimen("Y", 1.65, ANIMAL, "fur",
        "Both horns have attached bases and separate tips. Four hooves seated."),
    "crimson-alpine-cushion-shrub": Specimen("X", .78, PLANT, "cushion",
        "Burgundy leaf clusters overhang a common rock base. Removed a loose leaf fragment."),
    "deadwood-krummholz-snag": Specimen("Y", 3.2, ROCK, "deadwood",
        "Twisted wood encloses a stone at the root. Splintered upper branches remain distinct."),
    "frost-cleaved-basalt-buttress": Specimen("Y", 9., CLIFF, "basalt",
        "Cleaved column tops and a pale horizontal seam remain distinct."),
    "frost-cup-succulent-rosette": Specimen("Y", .30, PLANT, "succulent",
        "Forward-tilted waxy crown and basal offsets match the approved specimen."),
    "frost-shattered-talus-cluster": Specimen("X", 2.4, ROCK, "basalt",
        "Angular blocks share a gravel base. Crevices remain open at the surface."),
    "glacial-serac-ice-arch": Specimen("Y", 8., CLIFF, "ice",
        "Both piers are seated. The passage stays open beneath the fractured blue crown."),
    "glacier-frost-marmot": Specimen("Z", .66, (32000, 24000, 18000), "fur",
        "Four paws meet the floor. Ringed tail and facial whiskers remain visible."),
    "krummholz-alpine-pine": Specimen("Y", 4.6, (40000, 17500, 6500), "pine",
        "Reconnected detached canopy clusters to the crown. Open branch tiers and exposed roots retained."),
    "lichen-scree-boulder": Specimen("X", 1.5, ROCK, "lichen",
        "Ochre, chartreuse and pale lichen colonies cover one side of the fractured rock."),
    "ochre-tussock-sedge-clump": Specimen("Y", .64, PLANT, "sedge",
        "Grass blades lean above a stony root mat. Removed one disconnected blade sliver."),
    "overhanging-basalt-ledge": Specimen("Y", 7.5, CLIFF, "basalt",
        "Snow-capped shelf projects beyond the recessed column face."),
    "scree-burrow-scavenger": Specimen("Z", 1.15, (32000, 22000, 15000), "scutes",
        "Overlapping dorsal plates follow the back. Four clawed paws seated."),
    "thermal-ridge-soarer": Specimen("Y", .83, ANIMAL, "feathers",
        "Folded wings and closed tail match the perched source pose. Both feet seated."),
}
# Dielectric roughness endpoints and tangent-space XY strength.
FINISH = {
    "basalt": (.38, .84, 1.12), "brine": (.32, .86, 1.03), "ice": (.12, .47, .81),
    "lichen": (.22, .79, 1.05), "pine": (.46, .87, .96), "deadwood": (.58, .88, 1.07),
    "moss": (.45, .86, .84), "cushion": (.68, .92, .80), "succulent": (.38, .72, .76),
    "sedge": (.56, .86, .81), "fur": (.48, .88, .77), "feathers": (.42, .78, .73),
    "scutes": (.37, .85, .89),
}
ICE = "glacial-serac-ice-arch"
CONTACT_PAIRS = {"crag-horn-grazer": 2, "glacier-frost-marmot": 2,
                 "scree-burrow-scavenger": 2, "thermal-ridge-soarer": 1, ICE: 1}
ISLANDS = {
    "alpine-thermal-moss-hummock": [32], "crimson-alpine-cushion-shrub": [21],
    "ochre-tussock-sedge-clump": [23],
    "krummholz-alpine-pine": [60, 79, 94, 94, 95, 104, 108, 129, 132, 171, 196, 262, 305, 317, 530, 1026, 1106],
}


def components(bm):
    groups = []
    for seed in bm.verts:
        if seed.tag:
            continue
        seed.tag = True
        group = [seed]
        for vertex in group:
            for edge in vertex.link_edges:
                other = edge.other_vert(vertex)
                if not other.tag:
                    other.tag = True
                    group.append(other)
        groups.append(group)
    return sorted(groups, key=len)


def graft_canopy(bm, trunk, clusters):
    """Bridge opposing triangles across measured air gaps, retaining the scan atlas."""
    from mathutils.bvhtree import BVHTree

    bm.normal_update()
    uv = bm.loops.layers.uv.active
    bm.verts.index_update()
    coords = [v.co.copy() for v in bm.verts]
    attached = set(trunk)
    for group in reversed(clusters):
        # Face iteration order breaks equal-distance ties deterministically.
        target = [f for f in bm.faces if f.verts[0] in attached]
        tree = BVHTree.FromPolygons(coords, [[v.index for v in f.verts] for f in target], all_triangles=True)
        candidates = []
        loose = set(group)
        for face in bm.faces:
            if face.verts[0] not in loose:
                continue
            center = face.calc_center_median()
            point, normal, i, _ = tree.find_nearest(center)
            direction = (point - center).normalized()
            if direction.dot(face.normal) > .45 and direction.dot(normal) < -.45:
                candidates.append(((target[i].calc_center_median() - center).length, face, target[i]))
        require(candidates, "No facing triangles for canopy graft")
        gap, top, base = min(candidates, key=lambda item: item[0])
        require(gap < .065, "Unexpected canopy gap")
        a = list(base.verts)
        b = list(reversed(list(top.verts)))
        k = min(range(3), key=lambda k: sum((a[i].co-b[(i+k)%3].co).length_squared for i in range(3)))
        b = b[k:] + b[:k]
        # Sample a narrow strip of the branch-side atlas for the short graft.
        chart = [loop[uv].uv.copy() for loop in base.loops]
        chart_center = sum(chart[1:], chart[0].copy()) / 3
        bm.faces.remove(top)
        bm.faces.remove(base)
        for i in range(3):
            j = (i + 1) % 3
            tip_i = chart[i].lerp(chart_center, .50)
            tip_j = chart[j].lerp(chart_center, .50)
            for vertices, texcoords in [((a[i], a[j], b[j]), (chart[i], chart[j], tip_j)),
                                        ((a[i], b[j], b[i]), (chart[i], tip_j, tip_i))]:
                face = bm.faces.new(vertices)
                face.smooth = True
                for loop, coord in zip(face.loops, texcoords):
                    loop[uv].uv = coord
        attached.update(group)
        bm.normal_update()


def geometry(slug, folder):
    import bpy
    import bmesh
    import numpy as np
    from mathutils import Matrix, Vector
    from cook_glb import seat_feet

    require(bpy.app.version == (5, 3, 0), "Use Blender 5.3.0")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(SOURCE / (slug + ".glb")))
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
    require([len(g) for g in groups[:-1]] == ISLANDS.get(slug, []), f"{slug}: review changed components")
    if slug == "krummholz-alpine-pine":
        graft_canopy(bm, groups[-1], groups[:-1])
    else:
        for group in groups[:-1]:
            bmesh.ops.delete(bm, geom=group, context="VERTS")
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    require(all(e.is_manifold and e.is_contiguous for e in bm.edges) and bm.calc_volume(signed=True) > 0,
            f"{slug}: nonmanifold or inverted source")
    bm.to_mesh(mesh)
    bm.free()
    spec = ASSETS[slug]
    dec = obj.modifiers.new("Close LOD", "DECIMATE")
    dec.ratio = spec.lods[0] / len(mesh.polygons)
    dec.use_collapse_triangulate = True
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=dec.name)
    mesh = obj.data
    mesh.transform(Matrix.Rotation(math.pi / 2, 4, "Z"))
    points = np.array([v.co[:] for v in mesh.vertices])
    low, high = points.min(axis=0), points.max(axis=0)
    anchor = (low + high) * .5
    anchor[2] = low[2]
    scale = spec.metres / (high-low)["XZY".index(spec.axis)]
    mesh.transform(Matrix.Scale(scale, 4) @ Matrix.Translation(-Vector(anchor)))
    pairs = CONTACT_PAIRS.get(slug, 0)
    if pairs:
        stations = [-.20 * scale, .20 * scale] if pairs == 2 else [0.]
        obj["cwe_foot_stations_y"] = stations
        seat_feet(mesh, stations)
    mesh.update()
    bpy.data.orphans_purge(do_recursive=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / (slug + ".blend")))


def textures(slug):
    import numpy as np
    from PIL import Image

    doc, blob = read_glb(SOURCE / (slug + ".glb"))
    mat, = doc["materials"]
    pbr = mat["pbrMetallicRoughness"]

    def read(binding):
        with Image.open(io.BytesIO(image_blob(doc, blob, binding["index"]))) as im:
            im = im.convert("RGB").resize((SIZE, SIZE), Image.Resampling.LANCZOS)
            return np.asarray(im, dtype=np.float32) / 255

    def encode(array):
        return Image.fromarray(np.uint8(np.rint(255 * np.clip(array, 0, 1))))

    rgb = read(pbr["baseColorTexture"])
    r, g, b = rgb.transpose(2, 0, 1)
    lum = .2126*r + .7152*g + .0722*b
    green = read(pbr["metallicRoughnessTexture"])[..., 1]
    detail = .72*green + .28*lum
    finish = ASSETS[slug].finish
    low, high, normal_strength = FINISH[finish]
    normal = 2*read(mat["normalTexture"])-1
    normal[normal[..., 2] <= 0] = (0, 0, 1)
    normal[..., :2] *= normal_strength
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)

    orm_alpha = albedo_alpha = None
    if finish in ("basalt", "brine", "lichen"):
        # Pale neutral caps scatter light, damp pigmented lichen has a lower
        # roughness than bare fractured basalt. Keep the mineral strata visible.
        frost = smooth(.48, .87, lum) * (1-smooth(.04, .14, np.ptp(rgb, axis=2)))
        lichen = smooth(.04, .17, np.maximum(r, g)-b)
        detail = (.32+.57*detail) * (1-.62*lichen)
        detail += (1-detail) * frost
        rgb = rgb * (1-.07*lichen[..., None])
        if finish == "basalt":
            orm_alpha = frost
    elif finish == "ice":
        # Saturated blue channels transmit through clearer ice. White fracture
        # faces and frost scatter light and stay near opaque in the prop pass.
        clear = smooth(.03, .38, b-r) * (1-.75*smooth(.65, .94, lum))
        frost = smooth(.48, .91, lum) * (1-.70*clear)
        orm_alpha = clear
        albedo_alpha = 1-.34*clear
        detail = (.08+.25*detail) * (1-frost) + (.68+.32*detail)*frost
        rgb = rgb * (1-clear[..., None]*np.array([.13, .035, 0], dtype=np.float32))
    elif finish in ("fur", "feathers", "scutes"):
        # Smooth dark keratin on claws, horn and beak. Retain the broad diffuse
        # lobe on fur and the intermediate satin response on flight feathers.
        detail = .50*detail + .50*smooth(.05, .42, lum)
    elif finish in ("pine", "deadwood"):
        grain = smooth(.16, .62, lum)
        detail = .55*detail + .45*grain
    elif finish == "cushion":
        crimson = smooth(.025, .14, r-g)
        detail += (1-detail)*.60*crimson
    rough = low + (high-low)*detail
    albedo = np.dstack((rgb, albedo_alpha)) if albedo_alpha is not None else rgb
    orm = [np.ones_like(rough), rough, np.zeros_like(rough)]
    if orm_alpha is not None:
        orm.append(orm_alpha)
    return encode(albedo), encode(normal*.5+.5), encode(np.stack(orm, axis=2))


def attach_maps(slug, geometry_path, destination):
    raw = geometry_path.read_bytes()
    stream = io.BytesIO(raw)
    _, count, _, _ = read_geometry(stream)
    require(count == 0, "Expected geometry-only input")
    prefix = bytearray(raw[:stream.tell()])
    struct.pack_into("<I", prefix, 8 + 5*4, 3)
    mat = unpack(stream, "12f2I4iI")
    stream.read(mat[-1])
    name = slug.encode()
    with destination.open("wb") as output:
        output.write(prefix)
        output.write(struct.pack("<12f2I4iI", 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, .5,
                                 2 if slug == ICE else 0, 0, 0, 1, 2, -1, len(name)))
        output.write(name)
        for i, im in enumerate(textures(slug)):
            png = io.BytesIO()
            im.save(png, format="PNG")
            output.write(struct.pack("<5I", *im.size, len(im.getbands()), i == 0, png.tell()))
            output.write(png.getbuffer())
        output.write(memoryview(raw)[stream.tell():])


def check_lod(slug, pos, low, high):
    import numpy as np

    require(np.allclose(pos.min(axis=0), low, atol=2e-6)
            and np.allclose(pos.max(axis=0), high, atol=2e-6), "LOD bounds changed")
    pairs = CONTACT_PAIRS.get(slug, 0)
    if pairs:
        for left in (False, True):
            lateral = (pos[:, 0] < 0) == left
            supports = [lateral]
            if pairs == 2:
                supports = [lateral & (pos[:, 2] < 0), lateral & (pos[:, 2] >= 0)]
            for support in supports:
                require(abs(pos[support, 1].min()) < 2e-6, f"{slug}: floating support")

    tris = pos.astype(np.float64).reshape(-1, 3, 3)
    area = np.cross(tris[:, 1]-tris[:, 0], tris[:, 2]-tris[:, 0])
    require(np.all(np.any(area != 0, axis=1)) and np.sum(area*tris[:, 0]) > 0, "Collapsed or inverted LOD")
    points, welded = np.unique(pos, axis=0, return_inverse=True)
    faces = welded.reshape(-1, 3)
    edges = np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1).reshape(-1, 2)
    order = np.lexsort((edges.max(axis=1), edges.min(axis=1)))
    pairs = order.reshape(-1, 2)
    require(np.array_equal(edges[pairs[:, 0]], edges[pairs[:, 1], ::-1]),
            f"{slug}: open or inconsistently wound LOD")
    keys = edges[pairs[:, 0]]
    keys.sort(axis=1)
    require(not np.any(np.all(keys[:-1] == keys[1:], axis=1)), f"{slug}: nonmanifold edge")

    # Walk from each triangle corner across its outgoing edge and around its
    # vertex. A manifold vertex has exactly one circular fan, even at UV seams.
    twin = np.empty(len(edges), dtype=np.intp)
    twin[pairs] = pairs[:, ::-1]
    successor = 3*(twin//3) + (twin+1)%3
    label = np.arange(len(edges))
    for _ in range(len(edges).bit_length()):
        label = np.minimum(label, label[successor])
        successor = successor[successor]
    require(len(np.unique(label)) == len(points), f"{slug}: disconnected vertex fan")

    # Propagate the smallest vertex index across welded edges to catch detached
    # closed shells, which pass both the edge and vertex manifold checks.
    root = np.arange(len(points))
    while True:
        previous = root.copy()
        a, b = root[keys].T
        np.minimum.at(root, np.maximum(a, b), np.minimum(a, b))
        root = root[root]
        if np.array_equal(root, previous):
            break
    require(np.all(root == 0), f"{slug}: detached LOD component")


def inspect(slug, path):
    import numpy as np
    from PIL import Image

    spec = ASSETS[slug]
    raw = path.read_bytes()
    s = io.BytesIO(raw)
    bounds, texture_count, nv, ni = read_geometry(s)
    low, high, center = np.reshape(bounds[:9], (3, 3))
    dims = high-low
    require(np.isclose(dims["XYZ".index(spec.axis)], spec.metres, atol=1e-5)
            and np.allclose(center, (high+low)/2, atol=1e-5)
            and np.isclose(bounds[-1], np.linalg.norm(dims)/2), "Bad scale or culling bounds")
    require(np.allclose([center[0], low[1], center[2]], 0, atol=1e-5), "Bad ground pivot")
    mat = unpack(s, "12f2I4iI")
    require(texture_count == 3 and s.read(mat[-1]).decode() == slug and mat[14:18] == (0, 1, 2, -1)
            and mat[:14] == (1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, .5, 2 if slug == ICE else 0, 0),
            "Bad material factors or bindings")
    orm_mask = spec.finish in ("ice", "basalt")
    for i in range(texture_count):
        w, h, channels, srgb, n = unpack(s, "5I")
        im = Image.open(io.BytesIO(s.read(n)))
        has_alpha = (i == 0 and slug == ICE) or (i == 2 and orm_mask)
        require(im.format == "PNG" and im.size == (w, h) == (SIZE, SIZE) and srgb == (i == 0)
                and len(im.getbands()) == channels == 3 + int(has_alpha), "Bad embedded PNG")
        pixels = np.asarray(im)
        if i == 0 and has_alpha:
            require(155 < pixels[..., 3].min() < 215 and pixels[..., 3].max() == 255, "Bad ice transmission")
        if i == 1:
            normals = pixels.astype(np.float32)/127.5-1
            require(pixels[..., 2].min() >= 128 and np.allclose(np.linalg.norm(normals, axis=2), 1, atol=.008)
                    and pixels[..., :2].std(axis=(0, 1)).min() > 1, "Invalid normal map")
        if i == 2:
            rough = pixels[..., 1]
            lo, hi, strength = FINISH[spec.finish]
            require(pixels[..., 0].min() == 255 and pixels[..., 2].max() == 0 and rough.std() > 1
                    and rough.min() >= 255*lo-1 and rough.max() <= 255*hi+1, "Bad dielectric ORM")
            if orm_mask:
                mask = pixels[..., 3]
    counts, vertices, idx = geometry_arrays(s, nv, ni)
    normals, tangents = vertices[:, 3:6], vertices[:, 6:9]
    require(np.isfinite(vertices).all() and np.ptp(vertices[:, 10:], axis=0).min() > .8
            and np.allclose(np.linalg.norm(normals, axis=1), 1, atol=.001)
            and np.allclose(np.linalg.norm(tangents, axis=1), 1, atol=.001)
            and np.abs((normals*tangents).sum(axis=1)).max() < .001
            and np.all(abs(vertices[:, 9]) == 1), "Invalid vertices, UVs or tangent frame")
    start = 0
    for level, (target, count) in enumerate(zip(spec.lods, counts)):
        require(abs(target-count) <= 2, f"LOD {level}: {count} triangles outside budget")
        lod = vertices[idx[start:start+3*count]]
        check_lod(slug, lod[:, :3], low, high)
        if level == 0 and orm_mask:
            uv = np.clip((lod[:, 10:].reshape(-1, 3, 2).mean(axis=1)*SIZE).astype(int), 0, SIZE-1)
            require(np.ptp(mask[uv[:, 1], uv[:, 0]]) > 100, "Uniform mask on visible geometry")
        start += 3*count
    source = SOURCE / (slug + ".glb")
    strip = SOURCE / "previews" / (slug + "-turntable.png")
    with Image.open(strip) as im:
        require(im.format == "PNG" and im.size == (1920, 480), "Bad source turntable")
        im.verify()
    return dict(slug=slug, source_glb=str(source.relative_to(ROOT)), source_sha256=digest(source),
                cooked=str((COOKED/path.name).relative_to(ROOT)), sha256=hashlib.sha256(raw).hexdigest(),
                bytes=len(raw), lod_triangles=counts, dimensions_xyz_m=dims.round(6).tolist(),
                scale_reference=dict(axis=spec.axis, metres=spec.metres), pivot="bottom-center",
                forward_axis="-Z", up_axis="+Y", surface=spec.finish, normal_xy_strength=strength,
                roughness_range=[round(float(rough.min())/255, 4), round(float(rough.max())/255, 4)],
                orm_alpha=("clear ice scattering mask" if slug == ICE else "frost coverage") if orm_mask else None,
                alpha_mode="blend" if slug == ICE else "opaque",
                turntable=str(strip.relative_to(ROOT)), turntable_sha256=digest(strip), qa=spec.qa)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def blender(script, *args):
    core = str(min(os.sched_getaffinity(0)))
    subprocess.run(["taskset", "-c", core, os.environ.get("CWE_BLENDER", "/usr/local/bin/blender"), "-b", "--factory-startup",
                    "--threads", "6", "--python-exit-code", "1", "-P", str(script), "--", *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="Verify installed packages and manifest")
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK/"cook.lock").open("a") as lock, tempfile.TemporaryDirectory(dir=WORK) as tmp:
        fcntl.flock(lock, fcntl.LOCK_SH if args.validate else fcntl.LOCK_EX)
        stage = Path(tmp)
        records = []
        for slug, spec in ASSETS.items():
            path = (COOKED if args.validate else stage) / (slug + ".pbrbin")
            if not args.validate:
                blender(Path(__file__).resolve(), slug, stage)
                geom = stage / "geometry.pbrbin"
                blender(ROOT/"scripts/cook_glb.py", stage/(slug + ".blend"), "-o", geom, "--merge-parts",
                        "--no-ground-align", "--match-lod-bounds", "--lods", f"0,{spec.lods[1]},{spec.lods[2]}")
                attach_maps(slug, geom, path)
            records.append(inspect(slug, path))
            print(f"Verified {slug}: {records[-1]['lod_triangles']}", flush=True)
        manifest = "manifest.json"
        payload = json.dumps(dict(format="CWEPBR1", version=1, units="metres", blender="5.3.0",
                                  texture_size=SIZE, assets=records), indent=2) + "\n"
        if args.validate:
            require((COOKED/manifest).read_text() == payload, "Installed manifest differs")
        else:
            (stage/manifest).write_text(payload)
            COOKED.mkdir(parents=True, exist_ok=True)
            for name in [s + ".pbrbin" for s in ASSETS] + [manifest]:
                (stage/name).replace(COOKED/name)


if __name__ == "__main__":
    if "--" in sys.argv:
        slug, folder = sys.argv[sys.argv.index("--")+1:]
        geometry(slug, Path(folder))
    else:
        main()
