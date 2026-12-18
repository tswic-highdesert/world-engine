"""Inspect native LODs and closed collision components with Blender's independent BVH."""

import argparse
import hashlib
import json
import math
import struct
import sys
from collections import Counter
from pathlib import Path

from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_tree_lods import Surface


def check_proxy(path, expected):
    points, edges, volumes = [], Counter(), []
    count = 0
    for line in path.read_text().splitlines():
        words = line.split()
        if words[0] == "v":
            points.append(Vector(tuple(map(float, words[1:]))))
        elif words[0] == "o":
            volumes.append(0.0)
        elif words[0] == "f":
            a, b, c = (int(x) - 1 for x in words[1:])
            volumes[-1] += points[a].dot(points[b].cross(points[c])) / 6
            count += 1
            edges.update(((a, b), (b, c), (c, a)))
    if count != expected["triangles"] or len(volumes) != expected["closed_parts"]:
        raise ValueError(f"Collision counts differ for {path}")
    if min(volumes) <= 0 or any(
        n != 1 or edges[b, a] != 1 for (a, b), n in edges.items()
    ):
        raise ValueError(f"Open or incorrectly oriented collision component in {path}")


def cavity(surface):
    targets = []
    for face, kind in enumerate(surface.material):
        if kind == 32:
            a, b, c = surface.triangle(face)
            if 0.5 < a.y < 8:
                targets.append((a + b + c) / 3)
    # Sample 24 azimuths through the real opening. Require the same inner
    # point to be both exposed and hidden behind the outer bark in an orbit.
    exposed = 0
    for p in targets[:: max(1, len(targets) // 240)]:
        open_view = blocked = False
        for j in range(24):
            angle = j * math.tau / 24
            eye = Vector((11 * math.cos(angle), p.y + 0.35, 11 * math.sin(angle)))
            ray = p - eye
            _, _, hit, _ = surface.tree.ray_cast(
                eye, ray.normalized(), ray.length - 0.0015
            )
            open_view |= hit is None
            blocked |= hit is not None and surface.material[hit] == 30
        exposed += int(open_view and blocked)
    if not exposed:
        raise ValueError("No interior point revealed on orbit")
    return exposed


def inspect(folder):
    manifest = json.loads((folder / "vault-trees.json").read_text())
    result = {}
    for seed, entry in manifest["trees"].items():
        path = folder / f"vault-tree-{seed}.bin"
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Hash mismatch for {path}")
        check_proxy(folder / entry["collision"]["file"], entry["collision"])
        with path.open("rb") as f:
            if f.read(12) != b"RVBASE01" + struct.pack("<I", 1):
                raise ValueError(f"Invalid local tree {path}")
            f.seek(256 + 32, 1)
            surfaces = [Surface(f) for _ in range(3)]
            if f.read(1):
                raise ValueError(f"Trailing data in {path}")
        samples = list(surfaces[0].sample(6000))
        result[seed] = {}
        for name, surf in zip(("close", "flight", "distant"), surfaces):
            errors = sorted(surf.tree.find_nearest(p)[3] for p in samples)
            result[seed][name] = {
                "surface_p95_mm": round(1000 * errors[5699], 1),
                "surface_max_mm": round(1000 * errors[-1], 1),
                "revealed_inner_samples": cavity(surf),
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    args.output.write_text(json.dumps(inspect(args.folder), indent=2) + "\n")
