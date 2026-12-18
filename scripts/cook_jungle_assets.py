#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0"]
# ///
"""Cook the approved Tripo v3.5 jungle specimens using Blender 5.3.

    uv run scripts/cook_jungle_assets.py --previews
    uv run scripts/cook_jungle_assets.py --validate

Work files and four-angle proof sheets live under out/. Standalone validation
reads the shipped packages and their source fingerprints without Blender.
"""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import sys

# Blender's -P does not put the script directory on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cook_underwater_assets import ROOT, blender, image_blob, read_glb, smooth, write_glb

SOURCE = ROOT / "assets/jungle/tripo"
COOKED = ROOT / "assets/jungle/cooked"
WORK = ROOT / "out/jungle-stage3a"
PREVIEWS = ROOT / "out/jungle-stage3a-previews"

LANDMARK = "jungle macro landmark"
FLORA = "jungle hero flora"
EPIPHYTE = "jungle trunk epiphyte"
ASSETS = {
    "jungle-basalt-arch": (12., (28000, 12000, 3500), LANDMARK),
    "jungle-basalt-outcrop": (4.2, (22000, 9000, 2500), LANDMARK),
    "hollow-nurse-log": (4.8, (22000, 9000, 2500), LANDMARK),
    "root-draped-creek-boulder": (1.8, (18000, 7500, 2200), LANDMARK),
    "crimson-rosette-cluster": (1.2, (18000, 7500, 2200), FLORA),
    "alien-tree-fern-trunk": (3.4, (20000, 8500, 2500), FLORA),
    "amber-shelf-fungi-cluster": (1.1, (14000, 6000, 1800), EPIPHYTE),
    "amber-nectar-bell-pod": (1.1, (16000, 6800, 2000), FLORA),
    "trunk-epiphyte-bromeliad": (1.1, (15000, 6200, 1800), EPIPHYTE),
    "strangler-liana-root-cluster": (3.6, (20000, 8500, 2500), FLORA),
    "jade-ribbed-elephant-ear": (1.8, (16000, 6800, 2000), FLORA),
    "spore-lantern-mushroom-cluster": (.75, (14000, 6000, 1800), FLORA),
    "canopy-wing-glider": (.95, (20000, 8000, 2400), "jungle arboreal fauna"),
    "iridescent-jungle-beetle": (.26, (14000, 5800, 1800), "jungle floor fauna"),
    "creek-crest-amphibian": (.65, (16000, 6500, 2000), "jungle creek fauna"),
    "dappled-forest-grazer": (1.35, (20000, 8500, 2500), "jungle floor fauna"),
}
EMISSION = {
    "amber-nectar-bell-pod": ((.58, .24, .025), "amber pitcher chambers"),
    "spore-lantern-mushroom-cluster": ((.48, .21, .022), "amber caps and gills"),
    "creek-crest-amphibian": ((.42, .17, .015), "dorsal ridge glands"),
}
# Longitudinal centers of the feet in the +X-forward source scan, rear to front.
FOOT_STATIONS = {
    "canopy-wing-glider": (0., .266),
    "iridescent-jungle-beetle": (-.39, -.05, .433),
    "creek-crest-amphibian": (-.018, .277),
    "dappled-forest-grazer": (-.4, .09),
}
SIZE = 2048  # Same runtime atlas budget as cook_glb.py.


def length_scaled(slug):
    return ASSETS[slug][2].endswith("fauna") or slug == "hollow-nurse-log"


def clean_islands(bm, slug):
    import bmesh
    import numpy as np

    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-6)
    groups = []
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
                other = edge.other_vert(v)
                if not other.tag:
                    other.tag = True
                    pending.append(other)
        groups.append(group)

    largest = max(map(len, groups))
    slivers = 0
    for group in groups:
        points = np.array([v.co[:] for v in group])
        # Measured loose blade behind the tall pitcher arch, in Blender space.
        # Its length is 0.35 source units. Never strip a stalk by length alone.
        sliver = (slug == "amber-nectar-bell-pod" and len(group) < .025 * largest
                  and points[:, 0].max() < -.15 and points[:, 2].min() > .025
                  and points[:, 2].max() > .375)
        if sliver or (len(group) < .007 * largest and np.ptp(points, axis=0).max() < .035):
            bmesh.ops.delete(bm, geom=group, context="VERTS")
            slivers += int(sliver)
    if slug == "amber-nectar-bell-pod" and slivers != 1:
        raise ValueError("Expected one detached stem behind the pitcher arch")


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
    clean_islands(bm, slug)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(mesh)
    bm.free()
    target, budgets, _ = ASSETS[slug]
    dec = obj.modifiers.new("Close LOD", "DECIMATE")
    dec.ratio = budgets[0] / len(mesh.polygons)
    dec.use_collapse_triangulate = True
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=dec.name)
    mesh = obj.data
    mesh.calc_loop_triangles()
    uv = mesh.uv_layers.active.data
    points = np.array([v.co[:] for v in mesh.vertices])
    triangles = np.array([t.vertices[:] for t in mesh.loop_triangles])
    # Keep original glTF coordinates (+X nose, +Y up) for anatomical selections.
    np.savez(folder / "surface.npz", xyz=points[:, [0, 2, 1]][triangles] * [1, 1, -1],
             uv=np.array([[uv[i].uv[:] for i in t.loops] for t in mesh.loop_triangles]))
    low, high = points.min(axis=0), points.max(axis=0)
    anchor = (low + high) * .5
    anchor[2] = low[2]
    scale = target / (high - low)[0 if length_scaled(slug) else 2]
    # All 16 specimens have source front +X. The shelf's bark back faces +Z
    # after rotation, permitting flush mounting against a trunk's curved face.
    mesh.transform(Matrix.Rotation(math.pi / 2, 4, "Z") @ Matrix.Scale(scale, 4)
                   @ Matrix.Translation(-Vector(anchor)))
    if slug in FOOT_STATIONS:
        from cook_glb import seat_feet
        stations = [(x-anchor[0])*scale for x in FOOT_STATIONS[slug]]
        # The exporter carries these measured contacts into both reduced LODs.
        obj["cwe_foot_stations_y"] = stations
        seat_feet(mesh, stations)
    mesh.update()
    bpy.ops.export_scene.gltf(filepath=str(folder / "geometry.glb"), export_format="GLB",
                              use_selection=True, export_materials="NONE", export_texcoords=True,
                              export_normals=True, export_yup=True, export_extras=True)


def surface_masks(slug, folder):
    """Project source-space anatomical regions onto the same UVs used by LOD0."""
    import cv2
    import numpy as np

    with np.load(folder / "surface.npz") as surface:
        faces = surface["xyz"]
        x, y, z = faces.mean(axis=1).T
        uv = surface["uv"] * [1, -1] + [0, 1]
    triangles = np.rint((uv * SIZE - .5) * 16).astype(np.int32)
    def raster(values):
        mask = np.zeros((SIZE, SIZE), np.uint8)
        for tri, w in zip(triangles, values):
            cv2.fillConvexPoly(mask, tri, float(w * 255), shift=4)
        padded = cv2.dilate(mask, np.ones((3, 3), np.uint8))
        return cv2.GaussianBlur(padded, (3, 3), .7).astype(np.float32) / 255

    if slug == "spore-lantern-mushroom-cluster":
        # Centers, radii, underside slopes and crown heights of the seven caps
        # in the approved scan. Sloped underside planes follow the gill margin.
        caps = [(-.05, -.003, .21, .22, .288, .23, .51),
                (-.05, -.18, .145, .145, .078, .24, .226),
                (-.015, .163, .14, .145, .045, .12, .198),
                (.113, .010, .075, .075, -.187, .18, -.076),
                (.085, .199, .065, .065, -.221, .18, -.128),
                (.168, .092, .048, .046, -.275, .15, -.201),
                (.09, -.09, .05, .046, -.291, .15, -.216)]
        # Restrict each selection to the cap connected to its crown. Adjacent
        # stalks overlap several cap envelopes in projection.
        from collections import defaultdict
        _, indices = np.unique(faces.reshape(-1, 3), axis=0, return_inverse=True)
        neighbors = defaultdict(list)
        vertices = indices.reshape(-1, 3)
        for index, triangle in enumerate(vertices):
            for vertex in triangle:
                neighbors[vertex].append(index)
        normal = np.cross(faces[:, 1]-faces[:, 0], faces[:, 2]-faces[:, 0])
        vertical = abs(normal[:, 1]) / np.maximum(1e-12, np.linalg.norm(normal, axis=1))
        mask = np.zeros_like(x)
        for cx, cz, rx, rz, bottom, tilt, top in caps:
            radial = ((x-cx)/rx)**2 + ((z-cz)/rz)**2
            floor = bottom + tilt * (x-cx)
            selection = (1-smooth(.96, 1.15, radial)) * smooth(floor-.008, floor+.006, y)
            # At the cap center a near-vertical wall belongs to the stalk.
            underside = (1-smooth(.2, .5, radial)) * (1-smooth(bottom+.018, bottom+.065, y))
            selection *= 1 - underside * (1-smooth(.15, .48, vertical))
            active = (selection > 0) & (y < top)
            distance = radial + ((y-top)/rx)**2
            seed = np.argmin(np.where(active, distance, np.inf))
            pending = [seed]
            seen = np.zeros_like(active)
            seen[seed] = True
            while pending:
                for vertex in vertices[pending.pop()]:
                    for neighbor in neighbors[vertex]:
                        if active[neighbor] and not seen[neighbor]:
                            seen[neighbor] = True
                            pending.append(neighbor)
            mask = np.maximum(mask, selection * seen)
        # Where two specimens touch, flood fill alone also reaches the ring
        # on the neighboring stalk. Cut the central shaft below each gill roof.
        for cx, cz, rx, rz, bottom, tilt, _ in caps:
            radial = ((x-cx)/rx)**2 + ((z-cz)/rz)**2
            shaft = (1-smooth(.15, .25, radial)) * (1-smooth(bottom+.01, bottom+.05, y))
            mask *= 1-shaft
        return {"caps": raster(mask)}
    if slug == "amber-nectar-bell-pod":
        # Source-space envelopes terminate below each hood and lip. Colored
        # leaves, stems, and the unopened lateral bud fall outside these volumes.
        chambers = np.zeros_like(x)
        for cx, cz, radius, bottom, lip in [
                (.117, -.020, .086, -.040, .288),
                (-.027, -.182, .068, -.111, .135),
                (.043, -.099, .058, -.252, -.015)]:
            radial = ((x-cx)**2 + (z-cz)**2) / radius**2
            body = smooth(bottom-.008, bottom+.015, y) * (1-smooth(lip-.035, lip, y))
            chambers = np.maximum(chambers, body * (1-smooth(.85, 1.13, radial)))
        return {"chambers": raster(chambers)}
    if slug == "creek-crest-amphibian":
        ridge = smooth(-.28, -.19, x) * (1-smooth(.17, .235, x))
        ridge *= (1-smooth(.074, .091, abs(z))) * smooth(.028, .056, y)
        return {"glands": raster(ridge)}
    if slug == "canopy-wing-glider":
        return {"eye": raster((1-smooth(.018, .038, abs(y-.193))) *
                              (1-smooth(.018, .048, abs(x-.42))))}
    if slug == "dappled-forest-grazer":
        face = ((1-smooth(.024, .048, abs(x-.33))) * (1-smooth(.018, .039, abs(y-.306))))
        return {"face": raster(np.maximum(face, smooth(.405, .443, x))),
                "keratin": raster(np.maximum(1-smooth(-.454, -.420, y),
                                             (1-smooth(.030, .062, abs(z))) * smooth(.358, .411, y)))}
    if slug == "iridescent-jungle-beetle":
        return {"shell": raster(smooth(-.035, .045, y))}
    if slug in ("alien-tree-fern-trunk", "trunk-epiphyte-bromeliad"):
        return {"crown": raster(smooth(-.04, .13, y))}
    return {}


def calibrate(slug, rgb, orm, regions):
    import cv2
    import numpy as np

    r, g, b = rgb.transpose(2, 0, 1)
    lum = .2126*r + .7152*g + .0722*b
    # Only lift narrow near-black occlusion traps. Gains cap at 4% in sRGB.
    closing = cv2.morphologyEx(lum, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    lift = (1-smooth(.04, .20, lum)) * np.minimum(.04, (closing-lum)/(.05+lum))
    base = np.clip(rgb * (1+lift[..., None]), 0, 1)
    # Mix the source roughness with local photographic value for variation
    # even in regions where Tripo painted a nearly constant ORM channel.
    detail = .78 * orm[..., 1] + .22 * lum
    def band(low, high):
        return low + (high-low) * detail
    def mix(a, b, mask):
        return a + (b-a) * mask
    green = smooth(-.008, .05, g-r) * smooth(.015, .11, g-b)
    moss = smooth(-.045, .016, g-r) * smooth(.012, .075, g-b)
    amber = smooth(.04, .20, r-g) * smooth(.10, .30, r-b)
    dark = 1-smooth(.10, .29, lum)
    metal = np.zeros_like(lum)
    emission = None
    if "basalt" in slug or slug == "root-draped-creek-boulder":
        stone = band(.40, .65) if slug.startswith("root") else band(.62, .80)
        rough = mix(stone, band(.85, .96), moss)
    elif slug in ("strangler-liana-root-cluster", "hollow-nurse-log"):
        rough = mix(band(.61, .80), band(.85, .96), moss)
        if slug == "hollow-nurse-log":
            rough = mix(rough, band(.49, .67), amber)
    elif slug in ("crimson-rosette-cluster", "jade-ribbed-elephant-ear",
                  "trunk-epiphyte-bromeliad", "alien-tree-fern-trunk"):
        blades = mix(band(.65, .80), band(.28, .42), green)
        rough = mix(band(.76, .92), blades, regions.get("crown", 1))
        if slug == "alien-tree-fern-trunk":
            rough = mix(rough, band(.78, .91), amber)
    elif slug == "amber-shelf-fungi-cluster":
        rough = mix(band(.75, .92), band(.47, .68), smooth(.08, .23, r-b))
    elif slug == "amber-nectar-bell-pod":
        emission = regions["chambers"] * amber * smooth(.16, .41, g)
        rough = mix(mix(band(.64, .83), band(.32, .46), green), band(.29, .42), emission)
    elif slug == "spore-lantern-mushroom-cluster":
        emission = regions["caps"] * smooth(.48, .65, (r-b)/np.maximum(.02, r)) * smooth(.16, .45, r)
        rough = mix(mix(band(.52, .71), band(.85, .95), moss), band(.34, .49), emission)
    elif slug == "creek-crest-amphibian":
        emission = regions["glands"] * smooth(.026, .13, r-b) * smooth(.003, .052, r-g)
        rough = band(.20, .36)
    elif slug == "iridescent-jungle-beetle":
        shell = regions["shell"]
        metal = shell * band(.62, .91)
        rough = mix(band(.40, .60), band(.18, .32), shell)
    elif slug == "canopy-wing-glider":
        rough = mix(band(.45, .63), band(.65, .79), smooth(.018, .095, r-g))
        rough = mix(rough, band(.12, .20), regions["eye"] * dark)
    elif slug == "dappled-forest-grazer":
        rough = mix(band(.78, .92), band(.36, .54), regions["keratin"])
        rough = mix(rough, band(.13, .23), regions["face"] * dark)
    else:
        raise ValueError(slug)
    if emission is not None:
        # Transmitted light varies with pigment density. Reserve peak radiance
        # for thin bright flesh instead of flooding its photographic detail.
        emission *= .04 + .96 * lum**3
        peak = emission.max()
        if peak <= 0:
            raise ValueError(f"{slug}: no emissive tissue selected")
        emission /= peak
    orm[..., 0], orm[..., 1], orm[..., 2] = 1., rough, metal
    return base, emission


def retexture(slug, folder):
    import numpy as np
    from PIL import Image
    source, blob = read_glb(SOURCE / (slug + ".glb"))
    old = source["materials"][0]

    def read(index):
        image = Image.open(io.BytesIO(image_blob(source, blob, index))).convert("RGB")
        return np.asarray(image.resize((SIZE, SIZE), Image.Resampling.LANCZOS), dtype=np.float32) / 255

    pbr = old["pbrMetallicRoughness"]
    rgb = read(pbr["baseColorTexture"]["index"])
    normal = read(old["normalTexture"]["index"]) * 2 - 1
    orm = read(pbr["metallicRoughnessTexture"]["index"])
    base, mask = calibrate(slug, rgb, orm, surface_masks(slug, folder))
    # Filter the supplied OpenGL tangent-space scan, then restore unit vectors.
    # Dark/invalid padding must decode as flat normals when mip-filtered.
    invalid = normal[..., 2] <= 0
    normal[invalid] = [0., 0., 1.]
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)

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
        linear = mask[..., None] * radiance
        srgb = np.where(linear <= .0031308, 12.92 * linear, 1.055 * linear ** (1/2.4) - .055)
        mat.update(emissiveTexture=texture("Tissue emission", srgb), emissiveFactor=[1, 1, 1])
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


def verify_emissive_surface(slug, triangles, emission, height):
    """Sample LOD0 triangle centers through the shipping UVs, including dark regions."""
    import numpy as np
    centers = triangles.mean(axis=1)
    x, y, z = centers[:, :3].T
    if slug == "creek-crest-amphibian":
        dark = (y < .50 * height) | (z < -.17) | (abs(x) > .083)
    else:
        dark = y < (.20 if slug == "amber-nectar-bell-pod" else .17) * height
    uv = np.clip((centers[:, 10:12] * SIZE).astype(int), 0, SIZE-1)
    samples = emission[uv[:, 1], uv[:, 0]]
    if samples[dark].max() > 1 or np.count_nonzero(samples > 32) < 40:
        raise ValueError(f"{slug}: emission outside anatomy or missing on surface")


def inspect_package(slug, path, authored_glb=None):
    import numpy as np
    from PIL import Image
    budget = ASSETS[slug][1]
    length = length_scaled(slug)
    source = SOURCE / (slug + ".glb")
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
    require(np.isclose(dims[2 if length else 1], ASSETS[slug][0], atol=1e-4), "incorrect size")
    require(np.allclose((high+low)[[0, 2]], 0, atol=1e-4), "off-center X/Z")
    require(abs(low[1]) < 1e-4, "incorrect vertical pivot")
    require(np.isfinite(box).all() and (dims > 0).all(), "invalid bounds")
    require(np.allclose(box[6:9], (low+high)*.5, atol=2e-6)
            and np.isclose(box[9], np.linalg.norm(dims)*.5), "invalid sphere")
    require(textures == 3 + int(slug in EMISSION), "incorrect texture count")
    ranges = [unpack("2I") for _ in range(lods)]
    require(ranges == [(0, 1), (1, 1), (2, 1)], "incorrect LOD ranges")
    part = unpack("i9fI")
    require(part[:4] == (-1, 0., 0., 0.), "incorrect root pivot")
    require(np.allclose(part[4:10], box[:6], atol=2e-6), "incorrect part bounds")
    buf.read(part[-1])
    mat = unpack("12f2I4iI")
    buf.read(mat[-1])
    maps = mat[14:18]
    require(len(set(maps[:3])) == 3 and all(0 <= i < textures for i in maps[:3]), "missing PBR maps")
    require((0 <= maps[3] < textures) if slug in EMISSION else maps[3] == -1, "incorrect emission map")
    require(len(set(i for i in maps if i >= 0)) == textures, "aliased maps")
    require(np.allclose(mat[:6], 1.) and mat[9] == 1., "unexpected PBR factors")
    source_doc, source_blob = read_glb(source)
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
        require(w == h == SIZE and ch >= 3, "incorrect atlas dimensions")
        if i == maps[0]:
            pigment = source_doc["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
            original = Image.open(io.BytesIO(image_blob(source_doc, source_blob, pigment))).convert("RGB")
            original = np.asarray(original.resize((SIZE, SIZE), Image.Resampling.LANCZOS), dtype=np.int16)
            delta = pixels[..., :3] - original
            require(delta.min() >= 0 and np.all(delta <= original * .04 + .51), "photographic albedo drift")
        if i == maps[1]:
            normals = pixels[..., :3].astype(np.float32) / 127.5 - 1
            require(normals[..., 2].min() > 0 and np.allclose(
                np.linalg.norm(normals, axis=2), 1, atol=.008), "invalid tangent-space normal map")
            require(pixels[..., :2].std(axis=(0,1)).min() > 1, "flat normal map")
        if i == maps[3]:
            emission = pixels[..., 0].copy()
            peak = pixels[..., :3].max(axis=(0,1)) / 255
            linear = ((peak + .055)/1.055)**2.4
            require(np.allclose(linear, EMISSION[slug][0], atol=.008), "incorrect peak radiance")
            require(pixels.max() > 32 and (pixels[..., :3].max(axis=2) == 0).mean() > .1, "empty or unmasked emission")
            require(np.allclose(mat[6:9], 1.), "incorrect emissive factor")
        if i == maps[2]:
            require(pixels[..., 1].std() > 1, "uniform roughness")
            require(pixels[..., 0].min() == 255, "baked AO in ORM")
            metal = pixels[..., 2]
            require(metal.max() > 128 if slug == "iridescent-jungle-beetle" else metal.max() == 0,
                    "incorrect metallic response")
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
    require(np.allclose(np.linalg.norm(vertices[:, 6:9], axis=1), 1, atol=.001)
            and np.all(abs(np.sum(vertices[:, 3:6]*vertices[:, 6:9], axis=1)) < .001)
            and np.all(abs(vertices[:, 9]) == 1), "invalid tangent frame")
    require(np.ptp(vertices[:, 10:12], axis=0).min() > .8, "missing UV range")
    first = 0
    for j, count in enumerate(counts):
        pos = vertices[idx[first:first+count*3], :3]
        require(np.allclose(pos.min(axis=0), low, atol=2e-6)
                and np.allclose(pos.max(axis=0), high, atol=2e-6), f"incorrect LOD {j} bounds")
        if slug in FOOT_STATIONS:
            stations = -np.asarray(FOOT_STATIONS[slug]) * dims[2]
            station = abs(pos[:, 2, None]-stations).argmin(axis=1)
            for i in range(len(stations)):
                for left in (True, False):
                    sole = pos[(station == i) & ((pos[:, 0] < 0) == left), 1]
                    require(len(sole) and abs(sole.min()) < 2e-5, f"ungrounded foot at LOD {j}")
        first += count * 3
    if slug in EMISSION:
        close = vertices[idx[:counts[0]*3]].reshape(-1, 3, 12)
        verify_emissive_surface(slug, close, emission, dims[1])
    return {"slug": slug, "source_glb": str(source.relative_to(ROOT)),
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "cooked": str((COOKED / path.name).relative_to(ROOT)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size,
            "lod_triangles": counts, "dimensions_xyz_m": dims.tolist(),
            "pivot": "bottom-center", "forward_axis": "-Z",
            "scale_axis": "length (-Z)" if length else "height (+Y)",
            **({"mount": "Curved bark back faces +Z. Seat the rear extent against the trunk.",
                "back_offset_m": float(high[2])} if slug == "amber-shelf-fungi-cluster" else {}),
            "up_axis": "+Y", "subsystem": ASSETS[slug][2],
            "emissive": {"region": EMISSION[slug][1], "peak_linear_rgb": EMISSION[slug][0]}
                        if slug in EMISSION else None,
            "sss": None}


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
            budgets = ASSETS[slug][1]
            blender(ROOT / "scripts/cook_glb.py", glb, "-o", cooked, "--lods",
                    f"0,{budgets[1]},{budgets[2]}", "--merge-parts", "--match-lod-bounds")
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
