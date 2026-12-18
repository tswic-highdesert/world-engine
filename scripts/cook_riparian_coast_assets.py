#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["numpy==2.5.5", "pillow==13.0.0"]
# ///
"""Cook the sixteen coastal specimens with Blender 5.3.0 and the stock CWEPBR1 writer.

    uv run scripts/cook_riparian_coast_assets.py
    uv run scripts/cook_riparian_coast_assets.py --validate

Distances are metres. Bank pivots sit at the soil line, swimmers at the body
center and perching birds on their toes. Material maps share the scan UVs.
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
from cook_underwater_assets import ROOT, image_blob, read_glb

BASE = ROOT / "assets/riparian-coast"
SOURCE = BASE / "tripo"
COOKED = BASE / "cooked"
WORK = ROOT / "out/riparian-coast-qa/cook"
SIZE = 2048


@dataclass(frozen=True)
class Spec:
    axis: str
    metres: float
    lod: tuple
    surface: str
    qa: str
    pivot: str = "ground"
    burial: float = 0.


ASSETS = {
    "amphibious-creek-otter": Spec("Z", 1.35, (24000, 9600, 3200), "wet hide", "Horizontal body; tail and webbed feet visible.", "swim"),
    "armored-mud-skitterer-crab": Spec("X", .68, (24000, 9600, 3200), "carapace", "Both claws and splayed walking legs retained."),
    "barnacle-mussel-basalt-boulder": Spec("X", 2.25, (26000, 10600, 3300), "shell basalt", "Reattached one displaced 59-vertex shell to the rock."),
    "bleached-coastal-driftwood-snag": Spec("X", 4.3, (24000, 9800, 3000), "bleached wood", "Branches remain upright; split end grain visible."),
    "brackwater-marsh-pitcher-tuft": Spec("Y", .78, (18000, 7500, 2300), "pitcher", "Fluted cups open upward with intact rims."),
    "coastal-anemone-colony-rock": Spec("X", .84, (30000, 12500, 4200), "anemone rock", "Removed one floating four-vertex chip; tentacles retained."),
    "coastal-sea-stack-pinnacle": Spec("Y", 36., (38000, 16000, 5000), "stratified basalt", "Twin pinnacles and chalk band remain continuous."),
    "estuarine-wader-bird": Spec("Y", 1.18, (26000, 11000, 3800), "plumage", "Both toe fans seated; beak and thin shins preserved.", "perch"),
    "intertidal-rockpool-shelf": Spec("X", 2.75, (28000, 12000, 3800), "anemone rock", "Basin opens upward; coralline rim and polyps retained."),
    "mangrove-prop-root-tangle": Spec("Y", 2.4, (26000, 10800, 3400), "damp bark", "Open cage under the crown; root tips extend below soil.", "root-bank", .20),
    "moss-draped-driftwood-snag": Spec("X", 3.35, (24000, 10000, 3200), "mossy wood", "Shelf fungi remain beneath the moss-covered snag."),
    "pneumatophore-root-cluster": Spec("Y", 1.12, (20000, 8300, 2600), "damp bark", "Upright knees share one mud mound.", "root-bank", .10),
    "riparian-cup-lotus-clump": Spec("Y", 1.5, (24000, 10000, 3200), "lotus", "Reattached one displaced 399-vertex lower leaf."),
    "riverbank-mossy-cobble-cluster": Spec("X", 1.25, (20000, 8200, 2500), "mossy basalt", "Rounded cobbles retain distinct moss caps."),
    "stilted-mangrove-root-arch": Spec("Y", 4.8, (32000, 13500, 4300), "damp bark", "Open arch; flared roots embed below the bank.", "root-bank", .45),
    "wave-cut-basalt-ledge-cluster": Spec("X", 4.2, (28000, 12000, 3700), "wrack basalt", "Upright stepped ledge retains kelp and barnacles."),
}
# Per-surface roughness endpoints, tangent XY strength and wetness interpretation.
FINISH = {
    "wet hide": (.16, .38, .68, "Wet skin and darker creases."),
    "carapace": (.25, .55, .82, "Damp articulated shell with worn edges."),
    "plumage": (.44, .79, .75, "Diffuse folded feathers and smoother dark details."),
    "shell basalt": (.13, .78, .95, "Wet dark stone and mussels; chalky barnacles."),
    "stratified basalt": (.30, .87, 1., "Damp basalt columns and exposed chalk strata."),
    "mossy basalt": (.20, .87, .95, "Slick stone and rough moss caps."),
    "wrack basalt": (.17, .76, .93, "Wet stone and kelp with rough barnacle crust."),
    "anemone rock": (.12, .72, .82, "Wet polyp tissue on rough basalt and calcareous crust."),
    "damp bark": (.32, .83, 1., "Dark damp fissures and rough mossy bark."),
    "bleached wood": (.59, .90, 1., "Dry salt-bleached fibrous wood."),
    "mossy wood": (.32, .90, .96, "Sodden grain under rough velvet moss."),
    "pitcher": (.30, .54, .77, "Waxy cup walls with satin lips."),
    "lotus": (.25, .63, .76, "Glossy jade upper blades and velvety burgundy undersides."),
}
ISLANDS = {"barnacle-mussel-basalt-boulder": 59, "coastal-anemone-colony-rock": 4,
           "riparian-cup-lotus-clump": 399}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def components(bm):
    groups = []
    for v in bm.verts:
        v.tag = False
    for v in bm.verts:
        if v.tag:
            continue
        group = [v]
        v.tag = True
        for vertex in group:
            for edge in vertex.link_edges:
                other = edge.other_vert(vertex)
                if not other.tag:
                    other.tag = True
                    group.append(other)
        groups.append(group)
    return sorted(groups, key=len)


def geometry(slug, folder):
    import bmesh
    import bpy
    import numpy as np
    from mathutils import Matrix, Vector
    from cook_glb import seat_feet

    require(bpy.app.version == (5, 3, 0), "Use Blender 5.3.0")
    spec = ASSETS[slug]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(SOURCE / (slug + ".glb")))
    obj, = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    mesh = obj.data
    mesh.transform(obj.matrix_world)
    obj.matrix_world = Matrix.Identity(4)
    mesh.materials.clear()
    bpy.context.view_layer.objects.active = obj
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-6)
    groups = components(bm)
    expected = [ISLANDS[slug]] if slug in ISLANDS else []
    require([len(g) for g in groups[:-1]] == expected, f"{slug}: changed source components")
    if expected == [4]:
        bmesh.ops.delete(bm, geom=groups[0], context="VERTS")
    # Move the loose leaf and shell across their measured gaps, then union
    # at the overlap to preserve the original surface and its atlas islands.
    union = slug in ("barnacle-mussel-basalt-boulder", "riparian-cup-lotus-clump")
    if union:
        offset = ((-.002, .011, .0014) if slug.startswith("barnacle") else (.070, -.023, .019))
        for v in groups[0]:
            v.co += Vector(offset)
        loose = set(groups[0])
        for f in bm.faces:
            f.select_set(f.verts[0] in loose)
        bm.select_mode = {"FACE"}
        bm.select_flush_mode()
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(mesh)
    bm.free()
    if union:
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_mode(type="FACE")
        bpy.ops.mesh.intersect_boolean(operation="UNION", solver="EXACT")
        bpy.ops.mesh.quads_convert_to_tris()
        bpy.ops.object.mode_set(mode="OBJECT")
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    require(len(components(bm)) == 1 and bm.calc_volume(signed=True) > 0, f"{slug}: disconnected or inverted")
    require(all(e.is_contiguous for e in bm.edges), f"{slug}: open or inconsistent winding")
    bm.to_mesh(mesh)
    bm.free()
    mod = obj.modifiers.new("Close LOD", "DECIMATE")
    mod.ratio = spec.lod[0] / len(mesh.polygons)
    mod.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=mod.name)
    mesh = obj.data
    mesh.transform(Matrix.Rotation(math.pi / 2, 4, "Z"))
    points = np.array([v.co[:] for v in mesh.vertices])
    low, high = points.min(axis=0), points.max(axis=0)
    scale = spec.metres / (high - low)["XZY".index(spec.axis)]
    anchor = (low + high) * .5
    if spec.pivot != "swim":
        anchor[2] = low[2] + spec.burial / scale
    if spec.pivot == "perch":
        toes = points[points[:, 2] < low[2] + .035 * (high[2] - low[2])]
        anchor[:2] = (toes.min(axis=0)[:2] + toes.max(axis=0)[:2]) * .5
    mesh.transform(Matrix.Scale(scale, 4) @ Matrix.Translation(-Vector(anchor)))
    if spec.pivot == "perch":
        obj["cwe_foot_stations_y"] = [0.]
        seat_feet(mesh, [0.])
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
        img = Image.open(io.BytesIO(image_blob(doc, blob, binding["index"]))).convert("RGB")
        return img.resize((SIZE, SIZE), Image.Resampling.LANCZOS)

    albedo = read(pbr["baseColorTexture"])
    rgb = np.asarray(albedo).astype(np.float32) / 255
    orm = np.asarray(read(pbr["metallicRoughnessTexture"])).astype(np.float32) / 255
    normals = np.asarray(read(mat["normalTexture"])).astype(np.float32) / 127.5 - 1
    surface = ASSETS[slug].surface
    low, high, strength, _ = FINISH[surface]
    normals[normals[..., 2] <= 0] = (0, 0, 1)
    normals[..., :2] *= strength
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)
    normal_map = Image.fromarray(np.uint8(np.rint((normals + 1) * 127.5)))
    r, g, b = rgb.transpose(2, 0, 1)
    lum = .2126*r + .7152*g + .0722*b
    detail = .70 * orm[..., 1] + .30 * lum
    moss = np.clip((g - r + .018) * 12, 0, 1) * np.clip((g - b) * 14, 0, 1)
    tissue = None
    if surface == "anemone rock":
        # Burgundy closed polyps, teal oral discs and amber tentacles. Exclude
        # the pale pink coralline rim and the achromatic limpet shells.
        red = np.clip((r - 1.5*g) * 6, 0, 1) * np.clip((r - 1.25*b) * 6, 0, 1)
        teal = np.clip((g - r) * 12, 0, 1) * np.clip((b - r) * 12, 0, 1)
        amber = np.clip((r - g) * 9, 0, 1) * np.clip((g - b) * 12, 0, 1)
        tissue = np.maximum.reduce([red, teal, amber])
        detail = (.42 + .48*detail) * (1-tissue) + .20*detail*tissue
    elif surface in ("mossy basalt", "mossy wood", "damp bark"):
        detail = detail * (1-moss) + (.80 + .20*detail) * moss
    elif surface in ("shell basalt", "stratified basalt", "wrack basalt"):
        detail = .45*detail + .55*np.clip((lum-.10)*1.9, 0, 1)
    elif surface == "lotus":
        underside = np.clip((r-g)*12, 0, 1)
        detail = (.22+.32*detail)*(1-underside) + (.78+.22*detail)*underside
    rough = np.uint8(np.rint((low + (high-low) * detail) * 255))
    layers = [np.full_like(rough, 255), rough, np.zeros_like(rough)]
    if tissue is not None:
        layers.append(np.uint8(np.rint(255*tissue)))
    return albedo, normal_map, Image.fromarray(np.stack(layers, axis=-1))


def unpack(stream, fmt):
    layout = struct.Struct("<" + fmt)
    return layout.unpack(stream.read(layout.size))


def header(stream):
    require(stream.read(8) == b"CWEPBR1\0", "Bad package magic")
    version, flags, lods, parts, mats, maps, subs, nv, ni = unpack(stream, "9I")
    require((version, flags, lods, parts, mats, subs) == (1, 0, 3, 1, 1, 3), "Unexpected layout")
    bounds = unpack(stream, "10f")
    require([unpack(stream, "2I") for _ in range(3)] == [(0, 1), (1, 1), (2, 1)], "Bad LOD ranges")
    root = unpack(stream, "i9fI")
    require(root[:4] == (-1, 0., 0., 0.) and root[4:10] == bounds[:6], "Bad part bounds")
    stream.read(root[-1])
    return maps, nv, ni, bounds


def attach_maps(slug, geom, output):
    raw = geom.read_bytes()
    stream = io.BytesIO(raw)
    maps, _, _, _ = header(stream)
    require(maps == 0, "Expected untextured geometry")
    prefix = bytearray(raw[:stream.tell()])
    struct.pack_into("<I", prefix, 8 + 5*4, 3)
    mat = unpack(stream, "12f2I4iI")
    stream.read(mat[-1])
    name = slug.encode()
    with output.open("wb") as dest:
        dest.write(prefix)
        dest.write(struct.pack("<12f2I4iI", 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, .5,
                               0, 0, 0, 1, 2, -1, len(name)))
        dest.write(name)
        for i, img in enumerate(textures(slug)):
            png = io.BytesIO()
            img.save(png, format="PNG")
            dest.write(struct.pack("<5I", *img.size, len(img.getbands()), i == 0, png.tell()))
            dest.write(png.getbuffer())
        dest.write(memoryview(raw)[stream.tell():])


def check_surface(pos):
    """Match positions across UV seams and check winding on the indexed shipping mesh."""
    import numpy as np

    triangles = pos.reshape(-1, 3, 3)
    area = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    require(np.all(np.any(area != 0, axis=1)), "Zero-area triangle")
    require(np.sum(triangles[:, 0].astype(np.float64) * area) > 0, "Inside-out mesh")
    _, welded = np.unique(pos, axis=0, return_inverse=True)
    faces = welded.reshape(-1, 3)
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    forward = edges[edges[:, 0] < edges[:, 1]]
    backward = edges[edges[:, 0] > edges[:, 1], ::-1]
    outward, counts = np.unique(forward, axis=0, return_counts=True)
    inward, reverse_counts = np.unique(backward, axis=0, return_counts=True)
    require(np.array_equal(outward, inward) and (counts == 1).all() and (reverse_counts == 1).all(),
            "Open, nonmanifold or inconsistently wound LOD")


def inspect(slug, path):
    import numpy as np
    from PIL import Image

    spec = ASSETS[slug]
    raw = path.read_bytes()
    s = io.BytesIO(raw)
    maps, nv, ni, bounds = header(s)
    lo, hi, center = np.reshape(bounds[:9], (3, 3))
    dims = hi-lo
    require(np.isclose(dims["XYZ".index(spec.axis)], spec.metres, atol=1e-5), "Incorrect scale")
    require(np.allclose(center, (hi+lo)/2, atol=1e-5), "Incorrect bounds center")
    require(np.allclose(center if spec.pivot == "swim" else lo[1], -spec.burial, atol=1e-5), "Incorrect pivot")
    mat = unpack(s, "12f2I4iI")
    require(s.read(mat[-1]).decode() == slug and mat[14:18] == (0, 1, 2, -1) and maps == 3, "Bad maps")
    for i in range(maps):
        w, h, channels, srgb, n = unpack(s, "5I")
        image = Image.open(io.BytesIO(s.read(n)))
        require(image.format == "PNG" and image.size == (w, h) == (SIZE, SIZE)
                and len(image.getbands()) == channels and srgb == (i == 0), "Bad texture encoding")
        pixels = np.asarray(image)
        if i == 1:
            normals = pixels.astype(np.float32)/127.5-1
            require(pixels[..., 2].min() >= 128 and np.allclose(np.linalg.norm(normals, axis=2), 1, atol=.008)
                    and pixels[..., :2].std(axis=(0, 1)).min() > 1, "Invalid micro-normal map")
        if i == 2:
            rough = pixels[..., 1]
            low, high, strength, hint = FINISH[spec.surface]
            require(rough.std() > 1 and rough.min() >= 255*low-1 and rough.max() <= 255*high+1
                    and pixels[..., 0].min() == 255 and pixels[..., 2].max() == 0, "Bad dielectric ORM")
            if spec.surface == "anemone rock":
                require(channels == 4 and np.ptp(pixels[..., 3]) > 200, "Missing polyp tissue mask")
    counts = []
    offset = 0
    for lod in range(3):
        level, part, material, start, count = unpack(s, "5I")
        require((level, part, material, start) == (lod, 0, 0, offset) and count % 3 == 0, "Bad submesh")
        counts.append(count // 3)
        require(abs(counts[-1]-spec.lod[lod]) <= 3, "Triangle budget missed")
        offset += count
    vertices = np.frombuffer(s.read(48*nv), "<f4").reshape(nv, 12)
    idx = np.frombuffer(s.read(4*ni), "<u4")
    require(len(idx) == offset == ni and idx.max() < nv and not s.read(1), "Bad index range")
    require(np.isfinite(vertices).all() and np.ptp(vertices[:, 10:], axis=0).min() > .5, "Bad UVs or vertices")
    normals, tangents = vertices[:, 3:6], vertices[:, 6:9]
    require(np.allclose(np.linalg.norm(normals, axis=1), 1, atol=.001)
            and np.allclose(np.linalg.norm(tangents, axis=1), 1, atol=.001)
            and np.max(np.abs((normals*tangents).sum(axis=1))) < .001
            and np.all(abs(vertices[:, 9]) == 1), "Bad tangent frame")
    start = 0
    for count in counts:
        pos = vertices[idx[start:start+3*count], :3]
        check_surface(pos)
        require(np.allclose(pos.min(axis=0), lo, atol=1e-5) and np.allclose(pos.max(axis=0), hi, atol=1e-5),
                "LOD bounds changed")
        if spec.pivot == "perch":
            for side in [-1, 1]:
                require(abs(pos[pos[:, 0]*side > 0, 1].min()) < 1e-5, "Floating foot")
        start += 3*count
    source = SOURCE / (slug + ".glb")
    return dict(slug=slug, source_glb=str(source.relative_to(ROOT)),
                cooked=str((COOKED / path.name).relative_to(ROOT)),
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw), lod_triangles=counts,
                dimensions_xyz_m=dims.round(6).tolist(), scale_axis=spec.axis, pivot=spec.pivot,
                min_y_m=round(float(lo[1]), 6), forward_axis="-Z", up_axis="+Y",
                surface=spec.surface, wetness=hint, roughness_range=[round(float(rough.min())/255, 4),
                round(float(rough.max())/255, 4)], normal_xy_strength=strength,
                sss_mask="ORM alpha: pigmented polyp tissue (reserved)" if spec.surface == "anemone rock" else None,
                qa=spec.qa)


def blender(script, *args):
    # Serialize Blender's mesh evaluation as well as its render pool. Parallel
    # tangent evaluation otherwise changes final vertex bytes between cooks.
    core = str(min(os.sched_getaffinity(0)))
    subprocess.run(["taskset", "-c", core, "/usr/local/bin/blender", "-b", "--factory-startup", "-t", "6",
                    "--python-exit-code", "1", "-P", str(script), "--", *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="Check installed packages and manifest")
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "cook.lock").open("a") as lock, tempfile.TemporaryDirectory(dir=WORK) as tmp:
        fcntl.flock(lock, fcntl.LOCK_SH if args.validate else fcntl.LOCK_EX)
        stage = Path(tmp)
        records = []
        for slug, spec in ASSETS.items():
            path = (COOKED if args.validate else stage) / (slug + ".pbrbin")
            if not args.validate:
                blender(__file__, slug, stage)
                geom = stage / "geometry.pbrbin"
                blender(ROOT / "scripts/cook_glb.py", stage / (slug+".blend"), "-o", geom,
                        "--lods", f"0,{spec.lod[1]},{spec.lod[2]}", "--no-ground-align",
                        "--merge-parts", "--match-lod-bounds")
                attach_maps(slug, geom, path)
            records.append(inspect(slug, path))
            print("Validated", slug, records[-1]["lod_triangles"], flush=True)
        manifest = json.dumps(dict(format="CWEPBR1", version=1, blender="5.3.0", units="metres",
                                   atlas_px=SIZE, assets=records), indent=2) + "\n"
        if args.validate:
            require((COOKED / "manifest.json").read_text() == manifest, "Manifest differs from packages")
        else:
            COOKED.mkdir(parents=True, exist_ok=True)
            (stage / "manifest.json").write_text(manifest)
            for name in [s+".pbrbin" for s in ASSETS] + ["manifest.json"]:
                (stage / name).replace(COOKED / name)


if __name__ == "__main__":
    if "--" in sys.argv:
        slug, folder = sys.argv[sys.argv.index("--")+1:]
        geometry(slug, Path(folder))
    else:
        main()
