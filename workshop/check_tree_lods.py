"""Run with Blender in background to measure the cooked mesh using its independent BVH."""

import argparse
import json
import math
import random
import struct
import sys
from array import array
from bisect import bisect_left
from itertools import accumulate
from pathlib import Path

from mathutils import Vector
from mathutils.bvhtree import BVHTree


class Surface:
    def __init__(self, f):
        nv, ni = struct.unpack("<II", f.read(8))
        corners = list(struct.iter_unpack("<9f", f.read(36 * nv)))
        self.positions = [Vector(v[:3]) for v in corners]
        indices = array("H")
        indices.fromfile(f, ni)
        self.faces = list(zip(*[iter(indices)] * 3))
        self.material = [int(corners[a][8]) for a, _, _ in self.faces]
        self.tree = BVHTree.FromPolygons(self.positions, self.faces, all_triangles=True)

    def triangle(self, face):
        return [self.positions[i] for i in self.faces[face]]

    def sample(self, count):
        areas = []
        for i in range(len(self.faces)):
            a, b, c = self.triangle(i)
            areas.append((b - a).cross(c - a).length * 0.5)
        cdf = list(accumulate(areas))
        rng = random.Random(8651)
        for _ in range(count):
            a, b, c = self.triangle(bisect_left(cdf, rng.random() * cdf[-1]))
            u, v = math.sqrt(rng.random()), rng.random()
            yield a * (1 - u) + b * (u * (1 - v)) + c * (u * v)

    def cavity_reveals(self):
        # Shoot from the locked eye and the lateral eye at four seconds. Count
        # interior points hidden by bark at the first eye and open at the next.
        t = 4 / 5.8
        eyes = [Vector((x, 0.45, 17)) for x in (2.90, 2.90 + 2 * t * t * (3 - 2 * t))]
        wall = [i for i, kind in enumerate(self.material) if kind == 32]
        reveals = 0
        for face in wall:
            a, b, c = self.triangle(face)
            center = (a + b + c) / 3
            blockers = []
            for eye in eyes:
                ray = center - eye
                _, _, hit, _ = self.tree.ray_cast(
                    eye, ray.normalized(), ray.length - 0.001
                )
                blockers.append(None if hit is None else self.material[hit])
            reveals += blockers == [30, None]
        return {"revealed_by_slide": reveals, "wall_samples": len(wall)}


def check(bundle):
    results = {}
    with bundle.open("rb") as f:
        if f.read(8) != b"RVBASE01":
            raise ValueError("Unknown tree package")
        (count,) = struct.unpack("<I", f.read(4))
        f.read(4 * 64)
        for _ in range(count):
            host, *_ = struct.unpack("<ii6f", f.read(32))
            surfaces = [Surface(f) for _ in range(3)]
            samples = list(surfaces[0].sample(10000))
            site = results[str(host)] = {}
            for level, surf in zip(("close", "flight", "distant"), surfaces):
                error = sorted(surf.tree.find_nearest(p)[3] * 1000 for p in samples)
                entry = site[level] = {
                    "surface_p95_mm": round(error[9499], 2),
                    "surface_max_sampled_mm": round(error[-1], 2),
                }
                if host == -1:
                    entry.update(surf.cavity_reveals())
                    if not entry["revealed_by_slide"]:
                        raise ValueError(f"{level}: the hero lost the sliding reveal")
        if f.read(1):
            raise ValueError("Unexpected bytes after the final tree")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bundle", type=Path)
    ap.add_argument("report", type=Path)
    args = ap.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    args.report.write_text(json.dumps(check(args.bundle), indent=2) + "\n")
