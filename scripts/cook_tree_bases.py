#!/usr/bin/env python3
"""Cook indexed tree splices and optionally unpack their shipping meshes for the Model Room."""

import argparse
import hashlib
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCANS = ROOT / "third_party/buttress"
LOD = ("close", "flight", "distant")
CORNER = struct.Struct("<9f")
KINDS = {19: "moss", 30: "bark", 31: "sapwood", 32: "heartwood"}
MATERIALS = ("bark", "wood", "moss", "moss_normal")


def index_corners(raw):
    if len(raw) == 0 or len(raw) % (3 * CORNER.size):
        raise ValueError("Incomplete triangle list")
    vertices = bytearray()
    lookup = {}
    indices = array("H")
    low, high = [math.inf] * 3, [-math.inf] * 3
    for start in range(0, len(raw), CORNER.size):
        corner = raw[start : start + CORNER.size]
        index = lookup.get(corner)
        if index is None:
            v = CORNER.unpack(corner)
            if not all(map(math.isfinite, v)) or int(v[8]) not in KINDS:
                raise ValueError("Invalid tree vertex")
            for k in range(3):
                low[k] = min(low[k], v[k])
                high[k] = max(high[k], v[k])
            index = lookup[corner] = len(lookup)
            vertices.extend(corner)
        indices.append(index)
    return bytes(vertices), indices, low, high


def mesh_obj(path, vertices, indices, kinds=KINDS):
    # Read the actual serialized attribute and index buffers. OBJ uses the same
    # index for all three attributes. Only texture lookup units change.
    corners = list(CORNER.iter_unpack(vertices))
    with path.open("w") as f:
        f.write("mtllib trees.mtl\n")
        for x, y, z, nx, ny, nz, u, v, material in corners:
            kind = int(material)
            if kind == 19:
                axis = max(range(3), key=lambda k: abs((nx, ny, nz)[k]))
                u, v = (
                    (-z if nx >= 0 else z, y),
                    (x, -z if ny >= 0 else z),
                    (x if nz >= 0 else -x, y),
                )[axis]
                u, v = u / 0.65, v / 0.65
            elif kind in (30, 31, 32):
                u *= 1.95 if kind == 30 else 0.87
                v *= 1.04 if kind == 30 else 1.19
            f.write(
                f"v {x:.9g} {y:.9g} {z:.9g}\nvn {nx:.9g} {ny:.9g} {nz:.9g}\nvt {u:.9g} {v:.9g}\n"
            )
        material = None
        for i in range(0, len(indices), 3):
            ids = indices[i : i + 3]
            kind = int(corners[ids[0]][8])
            if kind != material:
                f.write(f"usemtl {kinds[kind]}\n")
                material = kind
            f.write("f " + " ".join(f"{j + 1}/{j + 1}/{j + 1}" for j in ids) + "\n")


def studio_materials(dest, refs):
    from export_buttress import unpack
    from PIL import Image, ImageOps

    for role in ("bark", "wood"):
        unpack(SCANS / refs[role], dest)
    for role in ("moss", "moss_normal"):
        shutil.copyfile(
            ROOT / "third_party/root_vault_bank" / refs[role], dest / refs[role]
        )
    # OBJ importers differ on multiplication of a texture by Kd. Bake the
    # material pigments into studio swatches. Runtime still samples the scans.
    wood = Path(refs["wood"]).stem
    bark = Path(refs["bark"]).stem
    with Image.open(dest / f"{wood}-albedo.png") as raw:
        grain = raw.convert("L", (0.21, 0.72, 0.07, 0)).point(lambda n: 1.22 * n + 15)
        for name, black, white in (
            ("sapwood", (74, 44, 23), (186, 139, 82)),
            ("heartwood", (33, 24, 16), (112, 82, 55)),
        ):
            ImageOps.colorize(grain, black, white).save(dest / f"{name}-pigment.png")
    with Image.open(dest / f"{bark}-albedo.png") as raw:
        channels = [
            band.point(lambda n, gain=gain: n * gain)
            for band, gain in zip(raw.split(), (0.70, 0.63, 0.53))
        ]
        Image.merge("RGB", channels).save(dest / "bark-pigment.png", compress_level=2)
    with Image.open(dest / refs["moss"]) as raw:
        scan = raw.convert("RGB")
        value = scan.convert("L", (0.21, 0.72, 0.07, 0))
        olive = ImageOps.colorize(value, (0, 0, 0), (218, 213, 158))
        Image.blend(olive, scan, 0.27).point(lambda n: 0.74 * n).save(
            dest / "moss-pigment.png"
        )
    with (dest / "trees.mtl").open("w") as f:
        for name, scan in (("bark", bark), ("sapwood", wood), ("heartwood", wood)):
            f.write(
                f"newmtl {name}\nKd 1 1 1\nmap_Kd {name}-pigment.png\nnorm {scan}-normal.png\nmap_Pr {scan}-roughness.png\n\n"
            )
        f.write(
            f"newmtl moss\nKd 1 1 1\nPr .89\nmap_Kd moss-pigment.png\nnorm {refs['moss_normal']}\n"
        )


def cook(args):
    if sys.byteorder != "little":
        raise ValueError("The native source exporter requires a little-endian machine")
    recipe = json.loads(args.recipe.read_text())
    refs = recipe["materials"]
    limits = recipe["triangle_limits"]
    sites = recipe["sites"]
    if len({s["host"] for s in sites}) != len(sites) or len(limits) != 3:
        raise ValueError(
            "Each host needs a unique site and the recipe needs three triangle limits"
        )
    names = [s["name"] for s in sites]
    if len(set(names)) != len(names) or any(
        not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", n) for n in names
    ):
        raise ValueError(
            "Use distinct site names containing lowercase letters, digits, hyphens or underscores"
        )
    for role in MATERIALS:
        if (
            not re.fullmatch(r"[A-Za-z0-9_-]+\.[A-Za-z0-9]+", refs[role])
            or len(refs[role]) > 63
        ):
            raise ValueError(
                "Material references must be local file names under 64 bytes"
            )
    subprocess.run(
        ["cmake", "-S", ROOT, "-B", args.build, "-DCMAKE_BUILD_TYPE=Release"],
        check=True,
    )
    subprocess.run(
        [
            "cmake",
            "--build",
            args.build,
            "--config",
            "Release",
            "--target",
            "tree_source",
        ],
        check=True,
    )
    source = next(
        p
        for d in (args.build, args.build / "Release")
        for n in ("tree_source", "tree_source.exe")
        if (p := d / n).is_file()
    )
    args.output.mkdir(parents=True, exist_ok=True)
    if args.studio:
        args.studio.mkdir(parents=True, exist_ok=True)
    report = {
        "recipe_sha256": hashlib.sha256(args.recipe.read_bytes()).hexdigest(),
        "materials": refs,
        "inputs": {},
        "sites": {},
    }
    packs = [SCANS / refs[role] for role in ("bark", "wood")]
    heights = [pack.with_suffix(".r8") for pack in packs]
    for file in [
        *packs,
        *heights,
        *(
            ROOT / "third_party/root_vault_bank" / refs[k]
            for k in ("moss", "moss_normal")
        ),
    ]:
        with file.open("rb") as f:
            report["inputs"][file.name] = hashlib.file_digest(f, "sha256").hexdigest()
    with tempfile.TemporaryDirectory(dir=args.output) as temp:
        stage = Path(temp)
        bundle = stage / "tree-bases.bin"
        with bundle.open("wb") as f:
            f.write(b"RVBASE01" + struct.pack("<I", len(sites)))
            for role in MATERIALS:
                name = refs[role].encode("ascii")
                f.write(struct.pack("64s", name))
            for site in sites:
                records, stats = [], {}
                for i, level in enumerate(LOD):
                    raw = stage / "corners"
                    subprocess.run(
                        [
                            source,
                            *heights,
                            str(site["host"]),
                            str(site["sector"]),
                            site["form"],
                            str(i),
                            raw,
                        ],
                        check=True,
                    )
                    vertices, indices, low, high = index_corners(raw.read_bytes())
                    tris = len(indices) // 3
                    if tris > limits[i]:
                        raise ValueError(
                            f"{site['name']} {level}: {tris} triangles exceed {limits[i]}"
                        )
                    stats[level] = {
                        "triangles": tris,
                        "vertices": len(vertices) // CORNER.size,
                        "gpu_bytes": len(vertices) + len(indices) * indices.itemsize,
                    }
                    records.append((vertices, indices, low, high))
                    if args.studio:
                        mesh_obj(
                            args.studio / f"{site['name']}-{level}.obj",
                            vertices,
                            indices,
                        )
                if (
                    sum(level["gpu_bytes"] for level in stats.values())
                    > recipe["resident_bytes_per_site"]
                ):
                    raise ValueError(f"{site['name']} exceeds its resident mesh budget")
                bounds = [
                    op(r[j][k] for r in records)
                    for op, j in ((min, 2), (max, 3))
                    for k in range(3)
                ]
                f.write(struct.pack("<ii6f", site["host"], site["sector"], *bounds))
                for vertices, indices, _, _ in records:
                    f.write(
                        struct.pack("<II", len(vertices) // CORNER.size, len(indices))
                    )
                    f.write(vertices)
                    indices.tofile(f)
                report["sites"][site["name"]] = {
                    **site,
                    "bounds_m": bounds,
                    "lods": stats,
                }
        report["bundle_sha256"] = hashlib.sha256(bundle.read_bytes()).hexdigest()
        (stage / "tree-bases.json").write_text(json.dumps(report, indent=2) + "\n")
        bundle.replace(args.output / bundle.name)
        (stage / "tree-bases.json").replace(args.output / "tree-bases.json")
    if args.studio:
        studio_materials(args.studio, refs)
    print(args.output / "tree-bases.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recipe", type=Path, default=ROOT / "workshop/tree-bases.json"
    )
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    parser.add_argument("--output", type=Path, default=ROOT / "assets/tree-bases")
    parser.add_argument(
        "--studio",
        type=Path,
        help="Also export the same three indexed meshes per site as OBJ with shared maps",
    )
    cook(parser.parse_args())
