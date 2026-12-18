#!/usr/bin/env python3
"""Cook the Micro-World Stage 2B close-up specimens into CWEPBR1 packages.

Each specimen goes through the same steps as a Tripo hero asset:

  1. Build or fetch the high-detail source and export it to
     out/micro-tripo/source/<slug>.glb for a turntable check.
  2. Clean it up: drop crumbs, ground the pivot, scale it to metres and
     decimate it to a close-up LOD0 of about 600 to 1,800 triangles.
  3. Bake albedo, tangent normal, roughness and AO from the source onto one
     clean UV layout at 1024 px, then calibrate the maps to matte values.
  4. Export out/micro-tripo/baked/<slug>.glb, render its turntable, and cook it
     with scripts/cook_glb.py into assets/micro-world/cooked/<slug>.pbrbin.
     LOD1 (about 200 to 500 triangles) comes from cook_glb.py.

Sources (see SPECIMENS) are CC0 Poly Haven photoscans where a matching
physical scan exists. Where none exists, the source is a high-poly sculpt
authored here. A Tripo multi-view .glb can replace any source: put it at
assets/micro-world/tripo/<slug>.glb and the cooker uses it as is.

Usage:
  python3 scripts/cook_micro_specimens.py [slug ...]     # cook all or some
  python3 scripts/cook_micro_specimens.py --validate      # check the catalog

Blender runs headless with 6 threads, one specimen at a time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COOKED = ROOT / "assets/micro-world/cooked"
TRIPO = ROOT / "assets/micro-world/tripo"
WORK = ROOT / "out/micro-tripo"
CACHE = WORK / "sources"
TEX = 1024
THREADS = 6
LOD0_RANGE = (600, 1800)
LOD1_RANGE = (200, 500)
LOD1_BUDGET = 380

# Every entry: engine micro-detail role, target size, LOD0 budget, matte
# roughness band, normal strength, and the CC0 scans it needs (if any).
SPECIMENS = {
    "desert-pebble-cluster": {
        "biomes": ["desert-sand-close", "highlands"],
        "replaces": "GritPebbleScatter",
        "source": "Poly Haven CC0 photoscans namaqualand_stones_01 + stone_01 (desert-varnish sandstone, jasper, quartz)",
        "scans": ["namaqualand_stones_01", "stone_01"], "license": "CC0 (Poly Haven)",
        "lod0": 1500, "rough": (0.70, 0.93), "normal": 1.0,
    },
    "cracked-salt-plate": {
        "biomes": ["desert-salt-close"],
        "replaces": "DesiccationCurl (salt pans)",
        "source": "Authored high-poly halite crust sculpt (no physical scan available)",
        "scans": [], "license": "Authored for this repo",
        "lod0": 1600, "rough": (0.58, 0.86), "normal": 1.0,
    },
    "woodland-bark-flake": {
        "biomes": ["woodland-floor", "micro-woodland", "micro-jungle"],
        "replaces": "BarkChipFlake",
        "source": "Poly Haven CC0 photoscan bark_debris_01",
        "scans": ["bark_debris_01"], "license": "CC0 (Poly Haven)",
        "lod0": 1400, "rough": (0.76, 0.95), "normal": 1.0,
    },
    "micro-shelf-fungus": {
        "biomes": ["woodland-floor", "micro-woodland", "micro-jungle"],
        "replaces": "MiniShelfFungiSprout",
        "source": "Authored turkey-tail bracket sculpt on a Poly Haven CC0 bark_debris_01 photoscan chunk",
        "scans": ["bark_debris_01"], "license": "CC0 (Poly Haven) bark; brackets authored for this repo",
        "lod0": 1700, "rough": (0.62, 0.90), "normal": 0.9,
    },
    "river-cobble-wet": {
        "biomes": ["micro-riparian", "ocean-coast-surf"],
        "replaces": "WetRiverPebbleCluster, DampPebbleCluster",
        "source": "Poly Haven CC0 photoscans namaqualand_rocks_01 + stone_01, abraded into water-worn cobbles",
        "scans": ["namaqualand_rocks_01", "stone_01"], "license": "CC0 (Poly Haven)",
        "lod0": 1500, "rough": (0.50, 0.80), "normal": 0.45,
    },
}


# ---------------------------------------------------------------------------
# Outer driver (plain python3)
# ---------------------------------------------------------------------------

def fetch_scan(asset: str) -> Path:
    """Download one CC0 Poly Haven glTF (2k maps) into the work cache."""
    dst = CACHE / asset
    gltf = dst / f"{asset}_2k.gltf"
    if gltf.exists():
        return gltf
    opener = urllib.request.build_opener()
    opener.addheaders = [("User-Agent", "asset-fetch/1.0")]
    with opener.open(f"https://api.polyhaven.com/files/{asset}") as r:
        node = json.load(r)["gltf"]["2k"]["gltf"]
    files = {Path(node["url"]).name: node["url"]}
    files.update({rel: f["url"] for rel, f in node.get("include", {}).items()})
    for rel, url in files.items():
        path = (dst / rel).resolve()
        if dst.resolve() not in path.parents:
            raise RuntimeError(f"Refusing path outside cache: {rel}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with opener.open(url) as r, open(path, "wb") as f:
            shutil.copyfileobj(r, f)
    return gltf


def run(cmd: list[str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        res = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
    if res.returncode != 0:
        tail = log.read_text().splitlines()[-25:]
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}\n" + "\n".join(tail))


def stitch(raw_dir: Path, stem: str, out: Path) -> None:
    from PIL import Image
    views = [raw_dir / f"{stem}_{v}.png" for v in ("hero34", "front", "side", "back")]
    imgs = [Image.open(p).convert("RGBA") for p in views]
    w, h = imgs[0].size
    strip = Image.new("RGB", (w * 4, h), (210, 212, 214))
    for i, im in enumerate(imgs):
        bg = Image.new("RGBA", im.size, (210, 212, 214, 255))
        bg.alpha_composite(im)
        strip.paste(bg.convert("RGB"), (i * w, 0))
    out.parent.mkdir(parents=True, exist_ok=True)
    strip.save(out)


def turntable(glb: Path, out_png: Path) -> None:
    raw = WORK / "turntables" / "raw"
    run(["blender", "-b", "--factory-startup", "-t", str(THREADS), "-P",
         str(ROOT / "scripts/render_glb_turntable.py"), "--", str(glb), str(raw.parent),
         "--yaw-offset", "0"], WORK / "logs" / f"{glb.stem}-turntable.log")
    stitch(raw, glb.stem, out_png)


def cook_report(path: Path) -> dict:
    """Read the sidecar report cook_glb.py writes next to each package."""
    return json.loads(path.with_suffix(path.suffix + ".json").read_text())


def cook(slug: str) -> dict:
    spec = SPECIMENS[slug]
    scans = {name: str(fetch_scan(name)) for name in spec["scans"]}
    job = WORK / "jobs" / f"{slug}.json"
    job.parent.mkdir(parents=True, exist_ok=True)
    tripo = TRIPO / f"{slug}.glb"
    job.write_text(json.dumps({
        "slug": slug, "spec": spec, "scans": scans, "work": str(WORK), "tex": TEX,
        "threads": THREADS, "tripo": str(tripo) if tripo.exists() else "",
    }))
    run(["blender", "-b", "--factory-startup", "-t", str(THREADS), "--python-exit-code", "1",
         "-P", str(Path(__file__).resolve()), "--", "--bake-job", str(job)],
        WORK / "logs" / f"{slug}-bake.log")
    source_glb = WORK / "source" / f"{slug}.glb"
    baked_glb = WORK / "baked" / f"{slug}.glb"
    turntable(source_glb, WORK / "turntables" / f"{slug}-source.png")
    turntable(baked_glb, WORK / "turntables" / f"{slug}-cooked.png")
    COOKED.mkdir(parents=True, exist_ok=True)
    out = COOKED / f"{slug}.pbrbin"
    run([sys.executable, str(ROOT / "scripts/cook_glb.py"), str(baked_glb), "-o", str(out),
         "--lods", f"0,{LOD1_BUDGET}", "--max-tex", str(TEX), "--no-skinning", "--merge-parts",
         "--match-lod-bounds"], WORK / "logs" / f"{slug}-cook.log")
    # The sidecar holds absolute local paths, so it stays in out/.
    sidecar = out.with_suffix(".pbrbin.json")
    shutil.move(sidecar, WORK / "baked" / sidecar.name)
    return manifest_entry(slug)


def manifest_entry(slug: str) -> dict:
    """Builds the manifest entry from a cooked package and its local bake reports."""
    spec = SPECIMENS[slug]
    out = COOKED / f"{slug}.pbrbin"
    report = json.loads((WORK / "baked" / f"{slug}.json").read_text())
    cooked = json.loads((WORK / "baked" / f"{slug}.pbrbin.json").read_text())
    tris = cooked["lod_triangles"]
    return {
        "slug": slug,
        "file": out.name,
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "bytes": out.stat().st_size,
        "source": spec["source"] if not report.get("tripo") else "Tripo multi-view .glb",
        "license": spec["license"] if not report.get("tripo") else "Tripo output",
        "generator": "Tripo multi-view" if report.get("tripo") else "Blender bake (Tripo MCP was not available)",
        "replaces": spec["replaces"],
        "biomes": spec["biomes"],
        "lod_tris": tris,
        "texture_px": TEX,
        "maps": ["albedo (sRGB)", "normal (tangent)", "ORM (AO, roughness, metal)"],
        "roughness_band": list(spec["rough"]),
        "bounds_m": cooked["bounds_m"]["size"],
        "source_tris": report["source_tris"],
    }


def validate() -> int:
    manifest = json.loads((COOKED / "manifest.json").read_text())
    bad = 0
    for entry in manifest["specimens"]:
        path = COOKED / entry["file"]
        tris = entry["lod_tris"]
        ok = (len(tris) == 2 and LOD0_RANGE[0] <= tris[0] <= LOD0_RANGE[1]
              and LOD1_RANGE[0] <= tris[1] <= LOD1_RANGE[1]
              and hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"])
        print(f"{'OK ' if ok else 'BAD'} {entry['slug']}: LOD tris {tris}")
        bad += not ok
    return 1 if bad else 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("slugs", nargs="*")
    p.add_argument("--validate", action="store_true")
    p.add_argument("--manifest-only", action="store_true",
                   help="rewrite manifest.json from existing cooks without baking")
    a = p.parse_args()
    if a.validate:
        return validate()
    slugs = a.slugs or list(SPECIMENS)
    for s in slugs:
        if s not in SPECIMENS:
            p.error(f"unknown specimen {s}")
    path = COOKED / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {"specimens": []}
    entries = {e["slug"]: e for e in manifest["specimens"]}
    for s in slugs:
        print(f"cooking {s} ...", flush=True)
        entries[s] = manifest_entry(s) if a.manifest_only else cook(s)
        e = entries[s]
        print(f"  LOD tris {e['lod_tris']}  bounds {e['bounds_m']} m  {e['bytes'] / 1e6:.1f} MB")
        lo0, lo1 = e["lod_tris"]
        if not (LOD0_RANGE[0] <= lo0 <= LOD0_RANGE[1] and LOD1_RANGE[0] <= lo1 <= LOD1_RANGE[1]):
            raise SystemExit(f"{s}: LOD budget out of range {e['lod_tris']}")
    manifest = {
        "format": "CWEPBR1",
        "stage": "Micro-World Stage 2B",
        "lod_ranges": {"lod0": list(LOD0_RANGE), "lod1": list(LOD1_RANGE)},
        "specimens": [entries[s] for s in SPECIMENS if s in entries],
    }
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {path.relative_to(ROOT)}")
    return 0


# ---------------------------------------------------------------------------
# Blender worker
# ---------------------------------------------------------------------------

def bl_worker(job_path: str) -> None:
    import bmesh
    import bpy
    import numpy as np
    from mathutils import Matrix, Vector, noise

    job = json.loads(Path(job_path).read_text())
    slug, spec, scans = job["slug"], job["spec"], job["scans"]
    work = Path(job["work"])
    size_px = int(job["tex"])
    rng = np.random.default_rng(int(hashlib.sha256(slug.encode()).hexdigest()[:8], 16))

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.render.threads_mode = "FIXED"
    scene.render.threads = int(job["threads"])

    def select_only(objs, active=None):
        bpy.ops.object.select_all(action="DESELECT")
        for o in objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = active or objs[0]

    def apply_all(o):
        select_only([o])
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        for m in list(o.modifiers):
            bpy.ops.object.modifier_apply(modifier=m.name)

    def import_scan(name):
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=scans[name])
        objs = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
        for o in objs:
            o.parent = None
        for o in list(set(bpy.data.objects) - before):
            if o.type != "MESH":
                bpy.data.objects.remove(o)
        for o in objs:
            apply_all(o)
        return sorted(objs, key=lambda o: o.name)

    def tris(o):
        return sum(len(p.vertices) - 2 for p in o.data.polygons)

    def strip_crumbs(o, keep_ratio=0.02):
        """Delete loose islands smaller than keep_ratio of the largest one."""
        bm = bmesh.new()
        bm.from_mesh(o.data)
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-7)
        seen, groups = set(), []
        for v in bm.verts:
            if v in seen:
                continue
            stack, grp = [v], []
            seen.add(v)
            while stack:
                cur = stack.pop()
                grp.append(cur)
                for e in cur.link_edges:
                    w = e.other_vert(cur)
                    if w not in seen:
                        seen.add(w)
                        stack.append(w)
            groups.append(grp)
        big = max(len(g) for g in groups)
        doomed = [v for g in groups if len(g) < keep_ratio * big for v in g]
        if doomed:
            bmesh.ops.delete(bm, geom=doomed, context="VERTS")
        bm.to_mesh(o.data)
        bm.free()

    def bounds(objs):
        pts = np.array([o.matrix_world @ v.co for o in objs for v in o.data.vertices])
        return pts.min(0), pts.max(0)

    def normalize(o, longest):
        """Scale so the longest horizontal extent is `longest`, ground at z=0."""
        apply_all(o)
        lo, hi = bounds([o])
        s = longest / max(hi[0] - lo[0], hi[1] - lo[1])
        o.data.transform(Matrix.Diagonal((s, s, s, 1)))
        lo, hi = bounds([o])
        o.data.transform(Matrix.Translation((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2])))

    def place(o, longest, xy, yaw, tilt=(0.0, 0.0), sink=0.15):
        normalize(o, longest)
        o.data.transform(Matrix.Rotation(tilt[0], 4, "X") @ Matrix.Rotation(tilt[1], 4, "Y"))
        o.data.transform(Matrix.Rotation(yaw, 4, "Z"))
        lo, hi = bounds([o])
        o.data.transform(Matrix.Translation((xy[0], xy[1], -lo[2] - sink * (hi[2] - lo[2]))))

    def join(objs, name):
        select_only(objs)
        bpy.ops.object.join()
        o = bpy.context.view_layer.objects.active
        o.name = name
        return o

    def decimate_to(o, budget):
        t = tris(o)
        if t > budget:
            select_only([o])
            m = o.modifiers.new("dec", "DECIMATE")
            m.ratio = budget / t
            m.use_collapse_triangulate = True
            bpy.ops.object.modifier_apply(modifier=m.name)
        select_only([o])
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.quads_convert_to_tris()
        bpy.ops.object.mode_set(mode="OBJECT")

    def mat(name, build):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        bsdf = nt.nodes["Principled BSDF"]
        build(nt, bsdf)
        return m

    # ----------------------------- sources -----------------------------
    def build_desert_pebbles():
        stones = import_scan("namaqualand_stones_01")
        hero, = import_scan("stone_01")
        layout = [  # longest extent (m), position, yaw
            (hero, 0.048, (0.004, -0.004), 0.6),
            (stones[1], 0.034, (-0.036, 0.018), 2.1),
            (stones[2], 0.027, (0.036, 0.022), 4.0),
            (stones[4], 0.025, (-0.010, 0.038), 1.1),
            (stones[0], 0.018, (0.030, -0.032), 3.3),
            (stones[3], 0.022, (-0.034, -0.026), 5.2),
        ]
        for o, longest, xy, yaw in layout:
            strip_crumbs(o)
            place(o, longest, xy, yaw, sink=0.18)
        return [(o, None) for o, *_ in layout]

    def build_bark_flake():
        pieces = import_scan("bark_debris_01")
        keep = [pieces[1], pieces[2]]
        for o in pieces:
            if o not in keep:
                bpy.data.objects.remove(o)
        place(keep[0], 0.085, (0.0, 0.004), 0.35, sink=0.05)
        place(keep[1], 0.058, (0.008, -0.020), 2.25, tilt=(0.0, 0.10), sink=0.0)
        for o in keep:
            strip_crumbs(o)
        return [(o, None) for o in keep]

    def build_river_cobbles():
        rocks = import_scan("namaqualand_rocks_01")
        hero, = import_scan("stone_01")
        rocks.append(hero)
        layout = [  # longest, xy, yaw, flatten
            (rocks[2], 0.046, (0.000, 0.000), 0.3, 0.62),
            (rocks[3], 0.036, (0.040, 0.016), 1.6, 0.70),
            (rocks[0], 0.030, (-0.036, 0.020), 2.7, 0.74),
            (rocks[1], 0.026, (-0.014, -0.034), 0.9, 0.66),
            (rocks[4], 0.020, (0.026, -0.030), 4.4, 0.70),
        ]
        pairs = []
        for o, longest, xy, yaw, flat in layout:
            strip_crumbs(o)
            place(o, longest, xy, yaw, sink=0.0)
            # River cobbles lie flat; squash the scan before abrading it.
            o.data.transform(Matrix.Diagonal((1, 1, flat, 1)))
            # Abrade a copy into a water-worn cobble: voxel remesh then a strong
            # volume-preserving smooth. The scan keeps its real pigment, baked
            # onto the rounded shape below.
            low = o.copy()
            low.data = o.data.copy()
            bpy.context.collection.objects.link(low)
            select_only([low])
            rm = low.modifiers.new("remesh", "REMESH")
            rm.mode = "VOXEL"
            rm.voxel_size = longest / 60
            sm = low.modifiers.new("smooth", "LAPLACIANSMOOTH")
            sm.iterations = 60
            sm.lambda_factor = 2.5
            sm.use_volume_preserve = True
            sm.use_normalized = True
            apply_all(low)
            low["cage"] = longest * 0.06
            low["ray"] = longest * 0.14
            pairs.append((o, low))
        return pairs

    def build_salt_plate():
        white = mat("halite", lambda nt, b: _salt_nodes(nt, b))
        pieces = []
        specs = [  # radius, center, yaw, lift, tilt
            (0.046, (0.000, 0.000), 0.3, 0.010, (0.05, -0.03)),
            (0.031, (0.058, 0.026), 1.9, 0.008, (-0.06, 0.08)),
            (0.026, (-0.050, 0.040), 3.9, 0.007, (0.07, 0.05)),
        ]
        for i, (radius, center, yaw, lift, tilt) in enumerate(specs):
            n = 8 + i % 2
            ang = np.sort(rng.uniform(0, 2 * np.pi, n))
            ang += (np.arange(n) * 2 * np.pi / n - ang) * 0.6
            rad = radius * rng.uniform(0.72, 1.0, n)
            poly = np.stack([np.cos(ang) * rad, np.sin(ang) * rad], 1)
            step = 0.0007
            span = radius * 1.05
            segs = int(2 * span / step)
            bm = bmesh.new()
            bmesh.ops.create_grid(bm, x_segments=segs, y_segments=segs, size=span)

            def inside(p):
                c = False
                for k in range(n):
                    a, b = poly[k], poly[(k + 1) % n]
                    if (a[1] > p[1]) != (b[1] > p[1]):
                        x = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
                        if p[0] < x:
                            c = not c
                return c

            def edge_dist(p):
                best = 1e9
                for k in range(n):
                    a, b = poly[k], poly[(k + 1) % n]
                    ab = b - a
                    t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1)
                    best = min(best, np.linalg.norm(p - (a + t * ab)))
                return best

            doomed = [f for f in bm.faces if not inside(np.array(f.calc_center_median()[:2]))]
            bmesh.ops.delete(bm, geom=doomed, context="FACES")
            loose = [v for v in bm.verts if not v.link_faces]
            bmesh.ops.delete(bm, geom=loose, context="VERTS")
            for v in bm.verts:
                p = np.array(v.co[:2])
                d = edge_dist(p)
                curl = max(0.0, 1.0 - d / 0.016) ** 2.2
                tex = noise.noise(Vector((p[0] * 260, p[1] * 260, i * 3.1)))
                v.co.z = lift * curl * (0.75 + 0.25 * tex) + 0.0006 * noise.noise(Vector((p[0] * 900, p[1] * 900, 1.7 + i)))
            me = bpy.data.meshes.new(f"salt{i}")
            bm.to_mesh(me)
            bm.free()
            o = bpy.data.objects.new(f"salt{i}", me)
            bpy.context.collection.objects.link(o)
            o.data.materials.append(white)
            sol = o.modifiers.new("solid", "SOLIDIFY")
            sol.thickness = 0.0055
            sol.offset = -1.0
            sol.use_even_offset = True
            vtex = bpy.data.textures.new(f"crackle{i}", "VORONOI")
            vtex.noise_scale = 0.0018
            vtex.distance_metric = "DISTANCE"
            vtex.color_mode = "INTENSITY"
            disp = o.modifiers.new("crystal", "DISPLACE")
            disp.texture = vtex
            disp.texture_coords = "LOCAL"
            disp.strength = 0.0007
            disp.mid_level = 0.5
            gtex = bpy.data.textures.new(f"grain{i}", "CLOUDS")
            gtex.noise_scale = 0.0006
            gtex.noise_depth = 2
            grain = o.modifiers.new("grain", "DISPLACE")
            grain.texture = gtex
            grain.texture_coords = "LOCAL"
            grain.strength = 0.00025
            apply_all(o)
            o.data.transform(Matrix.Rotation(tilt[0], 4, "X") @ Matrix.Rotation(tilt[1], 4, "Y"))
            o.data.transform(Matrix.Rotation(yaw, 4, "Z"))
            lo, hi = bounds([o])
            o.data.transform(Matrix.Translation((center[0], center[1], -lo[2] - 0.0012)))
            pieces.append((o, None))
        return pieces

    def _salt_nodes(nt, bsdf):
        n = nt.nodes
        l = nt.links
        geo = n.new("ShaderNodeNewGeometry")
        sep = n.new("ShaderNodeSeparateXYZ")
        l.new(geo.outputs["Normal"], sep.inputs[0])
        under = n.new("ShaderNodeMapRange")
        under.inputs["From Min"].default_value = -0.2
        under.inputs["From Max"].default_value = -0.75
        l.new(sep.outputs["Z"], under.inputs["Value"])
        tc = n.new("ShaderNodeTexCoord")
        nz = n.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 70.0
        nz.inputs["Detail"].default_value = 8.0
        l.new(tc.outputs["Object"], nz.inputs["Vector"])
        ramp = n.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.42
        ramp.color_ramp.elements[0].color = (0.80, 0.79, 0.75, 1)
        ramp.color_ramp.elements[1].position = 0.70
        ramp.color_ramp.elements[1].color = (0.93, 0.925, 0.905, 1)
        l.new(nz.outputs["Fac"], ramp.inputs["Fac"])
        mix = n.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.inputs["B"].default_value = (0.36, 0.31, 0.25, 1)
        l.new(under.outputs["Result"], mix.inputs["Factor"])
        l.new(ramp.outputs["Color"], mix.inputs["A"])
        l.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
        rough = n.new("ShaderNodeMapRange")
        rough.inputs["To Min"].default_value = 0.55
        rough.inputs["To Max"].default_value = 0.90
        l.new(under.outputs["Result"], rough.inputs["Value"])
        l.new(rough.outputs["Result"], bsdf.inputs["Roughness"])

    def build_fungus():
        """Turkey-tail brackets in overlapping tiers on a scanned bark chunk.

        Each bracket is a thin polar sheet. Its low cage is the sheet itself
        (kept, not decimated) and its high is a subdivided copy with growth
        ridges, so the bake rays only travel a fraction of a millimetre.
        """
        chunk = import_scan("bark_debris_01")
        base = chunk[1]
        for o in chunk:
            if o is not base:
                bpy.data.objects.remove(o)
        strip_crumbs(base)
        place(base, 0.075, (0.0, 0.0), 0.0, sink=0.05)
        lo, hi = bounds([base])
        long_x = (hi[0] - lo[0]) >= (hi[1] - lo[1])

        def side_anchor(t, side, inset):
            """Point on the bark top, `inset` metres in from one side edge."""
            ax, bx = (0, 1) if long_x else (1, 0)
            along = lo[ax] + (hi[ax] - lo[ax]) * t
            steps = np.linspace(hi[bx], lo[bx], 200) if side > 0 else np.linspace(lo[bx], hi[bx], 200)

            def cast(across):
                q = [0.0, 0.0, hi[2] + 0.05]
                q[ax], q[bx] = along, across
                ok, loc, _, _ = base.ray_cast(Vector(q), Vector((0, 0, -1)))
                return loc if ok else None

            for across in steps:
                edge = cast(across)
                if edge is not None:
                    inner = cast(across - side * inset)
                    hit = inner if inner is not None else edge
                    hit = Vector((edge.x, edge.y, hit.z))
                    if long_x:
                        hit.y -= side * inset
                    else:
                        hit.x -= side * inset
                    outward = Vector((0, side, 0)) if long_x else Vector((side, 0, 0))
                    return hit, outward
            return None, None

        def fungus_mat():
            def build(nt, bsdf):
                n, l = nt.nodes, nt.links
                attr = n.new("ShaderNodeAttribute")
                attr.attribute_name = "zone"
                ramp = n.new("ShaderNodeValToRGB")
                cr = ramp.color_ramp
                cr.interpolation = "EASE"
                bands = [(0.00, (0.10, 0.060, 0.032)), (0.14, (0.19, 0.11, 0.055)),
                         (0.27, (0.075, 0.07, 0.065)), (0.40, (0.33, 0.23, 0.13)),
                         (0.53, (0.15, 0.15, 0.16)), (0.65, (0.44, 0.35, 0.23)),
                         (0.77, (0.24, 0.23, 0.21)), (0.88, (0.62, 0.56, 0.45)),
                         (1.00, (0.76, 0.71, 0.60))]
                cr.elements[0].position, cr.elements[0].color = bands[0][0], (*bands[0][1], 1)
                cr.elements[1].position, cr.elements[1].color = bands[-1][0], (*bands[-1][1], 1)
                for pos, col in bands[1:-1]:
                    e = cr.elements.new(pos)
                    e.color = (*col, 1)
                l.new(attr.outputs["Fac"], ramp.inputs["Fac"])
                l.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
                bsdf.inputs["Roughness"].default_value = 0.80
            return mat("turkey-tail-cap", build)

        pore = mat("turkey-tail-pore", lambda nt, b: (
            b.inputs["Base Color"].__setattr__("default_value", (0.74, 0.69, 0.57, 1)),
            b.inputs["Roughness"].__setattr__("default_value", 0.90)))
        cap = fungus_mat()
        pairs = [(base, None)]
        specs = [  # radius, position along chunk, side, tier lift (m), yaw jitter
            (0.019, 0.42, +1, 0.0000, 0.10),
            (0.015, 0.60, +1, 0.0042, -0.22),
            (0.013, 0.26, +1, 0.0036, 0.30),
            (0.016, 0.52, -1, 0.0010, -0.12),
        ]
        for i, (R, t, side, lift, jit) in enumerate(specs):
            hit, outward = side_anchor(t, side, 0.28 * R)
            if hit is None:
                continue
            nr, nt_ = 4, 16
            span = math.radians(rng.uniform(165, 195))
            bm = bmesh.new()
            rows = []
            for ir in range(nr + 1):
                f = 0.14 + 0.86 * ir / nr
                row = []
                for it in range(nt_ + 1):
                    th = -span / 2 + span * it / nt_
                    rr = R * f * (1 + 0.07 * math.sin(th * 4 + i * 1.3) * f)
                    z = 0.0009 * math.sin(th * 3 + i) * f ** 2 + 0.06 * R * f ** 2
                    row.append(bm.verts.new((rr * math.cos(th), rr * math.sin(th), z)))
                rows.append(row)
            for ir in range(nr):
                for it in range(nt_):
                    bm.faces.new((rows[ir][it], rows[ir + 1][it], rows[ir + 1][it + 1], rows[ir][it + 1]))
            me = bpy.data.meshes.new(f"bracket{i}")
            bm.to_mesh(me)
            bm.free()
            low = bpy.data.objects.new(f"bracket{i}_low", me)
            bpy.context.collection.objects.link(low)
            sol = low.modifiers.new("solid", "SOLIDIFY")
            sol.thickness = 0.0018
            sol.offset = -1.0
            sol.use_even_offset = True
            # Creased rims keep the subdivided high on top of the low cage.
            sol.edge_crease_rim = 1.0
            apply_all(low)
            high = low.copy()
            high.data = me.copy()
            bpy.context.collection.objects.link(high)
            high.name = f"bracket{i}"
            high.data.materials.append(cap)
            high.data.materials.append(pore)
            sub = high.modifiers.new("sub", "SUBSURF")
            sub.levels = 3
            sub.render_levels = 3
            apply_all(high)
            # Pores face down: assign the pore material by normal, then add
            # concentric growth ridges and the radial colour zones.
            zone = high.data.attributes.new("zone", "FLOAT", "POINT")
            for poly in high.data.polygons:
                poly.material_index = 1 if poly.normal.z < -0.35 else 0
            for k, v in enumerate(high.data.vertices):
                r = math.hypot(v.co.x, v.co.y) / R
                ridge = 0.00012 * math.sin(r * 2 * math.pi * 9.0)
                v.co.z += ridge * min(1.0, r * 2)
                nz = 0.05 * noise.noise(Vector((v.co.x * 260, v.co.y * 260, i * 1.7)))
                zone.data[k].value = min(1.0, max(0.0, r ** 1.15 + nz))
            # Orient: fan outward from the chunk, lift the margin a little,
            # and bury the attachment point inside the bark.
            yaw = math.atan2(outward.y, outward.x) + jit
            for o in (low, high):
                o.data.transform(Matrix.Rotation(-0.16, 4, "Y"))
                o.data.transform(Matrix.Rotation(yaw, 4, "Z"))
                o.data.transform(Matrix.Translation((hit.x, hit.y, hit.z + lift - 0.0006)))
            low["keep"] = True
            low["cage"] = 0.0004
            low["ray"] = 0.0012
            pairs.append((high, low))
        return pairs

    # ------------------------------ build ------------------------------
    tripo = job.get("tripo")
    if tripo:
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=tripo)
        parts = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
        for o in parts:
            o.parent = None
            apply_all(o)
            strip_crumbs(o)
        high = join(parts, "high") if len(parts) > 1 else parts[0]
        normalize(high, {"desert-pebble-cluster": 0.10, "cracked-salt-plate": 0.12,
                         "woodland-bark-flake": 0.09, "micro-shelf-fungus": 0.075,
                         "river-cobble-wet": 0.10}[slug])
        pairs = [(high, None)]
    elif slug == "desert-pebble-cluster":
        pairs = build_desert_pebbles()
    elif slug == "woodland-bark-flake":
        pairs = build_bark_flake()
    elif slug == "river-cobble-wet":
        pairs = build_river_cobbles()
    elif slug == "cracked-salt-plate":
        pairs = build_salt_plate()
    elif slug == "micro-shelf-fungus":
        pairs = build_fungus()
    else:
        raise RuntimeError(f"unknown specimen {slug}")
    highs = [h for h, _ in pairs]

    source_tris = sum(tris(o) for o in highs)
    (work / "source").mkdir(parents=True, exist_ok=True)
    select_only(highs)
    bpy.ops.export_scene.gltf(filepath=str(work / "source" / f"{slug}.glb"), use_selection=True,
                              export_format="GLB", export_yup=True)

    # ------------------------------ LOD0 ------------------------------
    # Kept lows (thin sheets) spend their own triangles; the rest of the
    # budget is shared by surface area.
    budget = int(spec["lod0"])
    lows = []
    for high, low in pairs:
        if low is None:
            low = high.copy()
            low.data = high.data.copy()
            bpy.context.collection.objects.link(low)
            low.name = f"{high.name}_low"
        lows.append(low)
    kept = sum(tris(l) for l in lows if l.get("keep"))
    free = [(l, sum(p.area for p in l.data.polygons)) for l in lows if not l.get("keep")]
    total_area = sum(a for _, a in free) or 1.0
    for l, area in free:
        decimate_to(l, max(60, int((budget - kept) * area / total_area)))
    for l in lows:
        if l.get("keep"):
            decimate_to(l, tris(l))
        l.data.materials.clear()
        for layer in list(l.data.uv_layers):
            l.data.uv_layers.remove(layer)
        l.data.uv_layers.new(name="UVMap")
        for p in l.data.polygons:
            p.use_smooth = True
    # One shared atlas: unwrap all lows together in multi-object edit mode.
    select_only(lows)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(62), island_margin=0.006)
    bpy.ops.uv.pack_islands(margin=0.006)
    bpy.ops.object.mode_set(mode="OBJECT")

    # ------------------------------ bake ------------------------------
    images = {}
    for key in ("albedo", "normal", "rough", "ao"):
        img = bpy.data.images.new(f"{slug}-{key}", size_px, size_px, alpha=True, float_buffer=True)
        img.pixels[:] = np.zeros(size_px * size_px * 4, np.float32)
        images[key] = img
    bake_mat = bpy.data.materials.new("bake")
    bake_mat.use_nodes = True
    node = bake_mat.node_tree.nodes.new("ShaderNodeTexImage")
    bake_mat.node_tree.nodes.active = node
    for l in lows:
        l.data.materials.append(bake_mat)
    bake = scene.render.bake
    bake.use_selected_to_active = True
    bake.margin = 2
    bake.margin_type = "EXTEND"
    bake.use_pass_direct = False
    bake.use_pass_indirect = False
    bake.use_pass_color = True

    for high, low in zip(highs, lows):
        lo_b, hi_b = bounds([low])
        ext = float(max(hi_b - lo_b))
        bake.cage_extrusion = float(low.get("cage", ext * 0.02))
        bake.max_ray_distance = float(low.get("ray", ext * 0.05))
        # Other lows must not occlude AO or catch rays; other highs stay
        # visible so contact shadows between pieces bake in.
        for other in lows:
            other.hide_render = other is not low
        select_only([high, low], active=low)
        for kind, key, samples, kw in (
                ("DIFFUSE", "albedo", 1, {"pass_filter": {"COLOR"}}),
                ("NORMAL", "normal", 1, {"normal_space": "TANGENT"}),
                ("ROUGHNESS", "rough", 1, {}),
                ("AO", "ao", 48, {})):
            node.image = images[key]
            scene.cycles.samples = samples
            bpy.ops.object.bake(type=kind, use_clear=False, **kw)
    for l in lows:
        l.hide_render = False
    low = join(lows, "lod0") if len(lows) > 1 else lows[0]
    low.name = "lod0"

    def arr(key):
        a = np.array(images[key].pixels[:], dtype=np.float32).reshape(size_px, size_px, 4)
        return a[..., :3]

    covered = np.array(images["albedo"].pixels[:], dtype=np.float32).reshape(size_px, size_px, 4)[..., 3] > 0.5
    print(f"atlas coverage {covered.mean() * 100:.1f}%")

    def dilate(a, mask, steps=16):
        a = a.copy()
        m = mask.copy()
        for _ in range(steps):
            acc = np.zeros_like(a)
            cnt = np.zeros(m.shape, np.float32)
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
                sm = np.roll(np.roll(m, dy, 0), dx, 1)
                sa = np.roll(np.roll(a, dy, 0), dx, 1)
                acc += sa * sm[..., None]
                cnt += sm
            grow = (~m) & (cnt > 0)
            a[grow] = acc[grow] / cnt[grow][:, None]
            m = m | grow
        fill = a[m].mean(0) if m.any() else np.zeros(a.shape[-1])
        a[~m] = fill
        return a

    albedo = dilate(arr("albedo"), covered)
    normal = dilate(arr("normal"), covered)
    rough = dilate(arr("rough"), covered)[..., 0]
    ao = dilate(arr("ao"), covered)[..., 0]
    # Albedo: linear, kept inside physical bounds; no baked light (AO lives in ORM).
    lum = albedo[covered] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    albedo = np.clip(albedo, 0.012, 0.86)
    # Roughness: remap the scanned/authored variation into the matte band.
    lo_r, hi_r = spec["rough"]
    rn = (rough - np.percentile(rough[covered], 2)) / max(1e-4, np.percentile(rough[covered], 98) - np.percentile(rough[covered], 2))
    rough = lo_r + (hi_r - lo_r) * np.clip(rn, 0, 1)
    # Cavities read rougher (dust in crevices); never glossy.
    rough = np.clip(rough + 0.06 * (1 - ao), lo_r, hi_r)
    ao = np.clip(0.18 + 0.82 * ao, 0.18, 1.0)
    nrm = normal * 2 - 1
    nrm[..., :2] *= float(spec["normal"])
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-8
    normal = nrm * 0.5 + 0.5

    def to_image(name, rgb, srgb):
        img = bpy.data.images.new(name, size_px, size_px, alpha=False)
        img.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
        if srgb:
            rgb = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * np.power(np.maximum(rgb, 0), 1 / 2.4) - 0.055)
        px = np.ones((size_px, size_px, 4), np.float32)
        px[..., :3] = np.clip(rgb, 0, 1)
        img.pixels[:] = px.ravel()
        path = work / "baked" / f"{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        img.filepath_raw = str(path)
        img.file_format = "PNG"
        img.save()
        return img

    alb_img = to_image(f"{slug}_albedo", albedo, True)
    nrm_img = to_image(f"{slug}_normal", normal, False)
    orm = np.stack([ao, rough, np.zeros_like(ao)], -1)
    orm_img = to_image(f"{slug}_orm", orm, False)

    # ------------------------------ material ------------------------------
    low.data.materials.clear()
    m = bpy.data.materials.new(slug)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    t_alb = nt.nodes.new("ShaderNodeTexImage")
    t_alb.image = alb_img
    nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])
    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.image = nrm_img
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(t_nrm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    t_orm = nt.nodes.new("ShaderNodeTexImage")
    t_orm.image = orm_img
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(t_orm.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
    group = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
    group.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    gnode = nt.nodes.new("ShaderNodeGroup")
    gnode.node_tree = group
    nt.links.new(sep.outputs["Red"], gnode.inputs["Occlusion"])
    low.data.materials.append(m)

    for o in highs:
        bpy.data.objects.remove(o)
    lo, hi = bounds([low])
    low.data.transform(Matrix.Translation((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2])))
    select_only([low])
    bpy.ops.export_scene.gltf(filepath=str(work / "baked" / f"{slug}.glb"), use_selection=True,
                              export_format="GLB", export_yup=True, export_image_format="AUTO")
    (work / "baked" / f"{slug}.json").write_text(json.dumps({
        "slug": slug, "source_tris": source_tris, "lod0_tris": tris(low),
        "tripo": bool(tripo), "albedo_mean": float(lum.mean()),
    }))
    print(f"BAKED {slug}: source {source_tris} tris -> LOD0 {tris(low)} tris")


if __name__ == "__main__":
    if "--bake-job" in sys.argv:
        bl_worker(sys.argv[sys.argv.index("--bake-job") + 1])
    else:
        sys.exit(main())
