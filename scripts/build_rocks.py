#!/usr/bin/env python3
"""Bake the offline scan library for the native viewer and Blender model room."""
import argparse
import hashlib
import json
import math
import re
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "third_party/namaqualand_rocks"
TILE = 2048


def bake_materials(output, sources):
    # OBJ UVs start at bottom left. Pillow's paste offsets start at top left.
    # Leave the fourth tile neutral for the study floor. The five pebbles
    # already share the third scan's UV layout.
    for suffix, filename, background in [
        ("diff", "rock.png", (96, 100, 102)),
        ("nor_gl", "rock_normal.png", (128, 128, 255)),
        ("arm", "rock_roughness.png", 230),
    ]:
        mode = "L" if suffix == "arm" else "RGB"
        atlas = Image.new(mode, (TILE * 2, TILE * 2), background)
        for index, source in enumerate(sources):
            image_path = SOURCES / source / "textures" / f"{source}_{suffix}_2k.jpg"
            with Image.open(image_path) as scan:
                if scan.size != (TILE, TILE):
                    raise ValueError(f"Unexpected scan size in {image_path}")
                tile = scan.getchannel("G") if suffix == "arm" else scan.convert(mode)
                atlas.paste(tile, (index % 2 * TILE, (1 - index // 2) * TILE))
        atlas.save(output / filename, compress_level=2)
    Image.new("RGB", (1, 1), (128, 128, 128)).save(output / "unused.png")
    (output / "rock.mtl").write_text("newmtl rock\nmap_Kd rock.png\n"
                                     "newmtl stem\nmap_Kd unused.png\n"
                                     "newmtl blade\nmap_Kd unused.png\n")
    settings = {name: {"tip_flex": 0, "roughness": 1} for name in ("rock", "stem", "blade")}
    (output / "materials.json").write_text(json.dumps(settings, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/rocks")
    parser.add_argument("--recipe", type=Path, default=ROOT / "assets/rocks/library.json")
    parser.add_argument("--render", action="store_true", help="also render both LOD0 studies")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    recipe = json.loads(args.recipe.read_text())
    names = set()
    for group, entries in recipe.items():
        if not re.fullmatch(r"[a-z][a-z0-9-]*", group) or not entries:
            parser.error("each study needs a simple name and at least one specimen")
        for rock in entries:
            name = rock["name"]
            if name in names or not re.fullmatch(r"[a-z][a-z0-9-]*", name):
                parser.error(f"invalid or duplicate rock name {name!r}")
            names.add(name)
            budgets = rock["triangles"]
            if (len(budgets) != 3 or not all(type(n) is int for n in budgets)
                    or not budgets[0] > budgets[1] > budgets[2] >= 4):
                parser.error(f"{name} needs three decreasing triangle budgets")
            if not (math.isfinite(rock["length_m"]) and rock["length_m"] > 0):
                parser.error(f"{name} needs a positive length in metres")
    sources = sorted({rock["source"] for group in recipe.values() for rock in group})
    if len(sources) > 3:
        parser.error("the rock atlas holds three unique scan materials")
    manifest = json.loads((SOURCES / "sources.json").read_text())
    for source in sources:
        for name, info in manifest[source]["files"].items():
            if hashlib.md5((SOURCES / name).read_bytes()).hexdigest() != info["md5"]:
                raise ValueError(f"Scan checksum mismatch in {name}")
    # Keep the last complete bake usable when source import or rendering fails.
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".rock-bake-") as temp:
        stage = Path(temp)
        bake_materials(stage, sources)
        command = ["blender", "-b", "-t", "8", "--factory-startup", "--python-exit-code", "1",
                   "-P", str(ROOT / "scripts/rock_meshes.py"), "--", str(args.recipe.resolve()),
                   str(stage)]
        subprocess.run(command + (["--render"] if args.render else []), check=True)
        for path in sorted(stage.iterdir(), key=lambda item: item.name == "catalog.json"):
            path.replace(output / path.name)


if __name__ == "__main__":
    main()
