"""Rounded carcasses, staggered shoulder lugs and sealed electric hubs."""

from math import cos, sin, pi
from geometry import mesh, turned, bolt


def wheel(name, x, y, r, width, m, parent):
    z = r

    def lathe(label, profile, mat, smooth=True):
        return turned(name + " | " + label, profile, (x, y, z), (0, 1, 0), mat, 96, smooth, 0, parent)

    half = width / 2
    core = r - 0.014
    section = [
        (-1, 0.72),
        (-1, 0.78),
        (-0.96, 0.84),
        (-0.82, 0.91),
        (-0.64, 0.955),
        (-0.42, 0.983),
        (0, 1),
        (0.42, 0.983),
        (0.64, 0.955),
        (0.82, 0.91),
        (0.96, 0.84),
        (1, 0.78),
        (1, 0.72),
    ]
    lathe("rounded carcass", [(s * half, core * f) for s, f in section], m["tire"])
    verts = []
    faces = []
    # Each crown block has one relief notch and a slight directional sweep.
    for row in range(-2, 3):
        cy = row * 0.347
        count = 38 if width > 0.2 else 35
        for j in range(count):
            a = 2 * pi * (j + (0.46 if row % 2 else 0) + abs(row) * 0.055) / count
            start = len(verts)
            pattern = [
                (-0.92, -1),
                (0.70, -1),
                (1, -0.63),
                (1, 0.44),
                (0.39, 0.44),
                (0.39, 1),
                (-0.78, 1),
                (-1, 0.67),
            ]
            for rise, inset in ((-0.006, 1), (0.0115, 1), (0.014, 0.90)):
                for u, v in pattern:
                    u *= inset
                    v *= inset
                    s = cy + v * 0.19
                    ang = a + (u * 0.79 + v * (0.23 if row <= 0 else -0.23)) * pi / count
                    # Rounded lateral profile carries blocks down shoulders.
                    dist = core * (1 - 0.087 * s * s - 0.09 * s**4) + rise
                    verts.append((x + dist * sin(ang), y + s * half, z + dist * cos(ang)))
            n = len(pattern)
            faces.append(tuple(start + i for i in reversed(range(n))))
            for level in (start, start + n):
                faces.extend(
                    (level + i, level + (i + 1) % n, level + n + (i + 1) % n, level + n + i) for i in range(n)
                )
            faces.append(tuple(start + 2 * n + i for i in range(n)))
    mesh(name + " | keyed off-road blocks", verts, faces, m["tire"], parent=parent)
    for sign in (-1, 1):

        def stack(label, profile, mat, segments=72):
            return turned(
                name + " | " + label,
                [(d, rr) for d, rr in profile],
                (x, y + sign * half, z),
                (0, sign, 0),
                mat,
                segments,
                True,
                0,
                parent,
            )

        stack("bead lip", [(-0.007, r * 0.747), (0.002, r * 0.746), (0.004, r * 0.717)], m["rubber"])
        stack(
            "rim flange",
            [(-0.005, r * 0.712), (0.005, r * 0.708), (0.007, r * 0.672), (0.002, r * 0.658)],
            m["alloy"],
        )
        stack("oil seal", [(0.002, r * 0.669), (0.009, r * 0.649), (0.009, r * 0.607)], m["steel"])
        stack(
            "dished planetary cover",
            [
                (0.008, r * 0.615),
                (0.014, r * 0.612),
                (0.015, r * 0.58),
                (0.010, r * 0.556),
                (0.012, r * 0.53),
                (0.024, r * 0.39),
                (0.027, r * 0.22),
            ],
            m["bone"],
        )
        stack("bearing cap", [(0.025, r * 0.22), (0.034, r * 0.197), (0.034, r * 0.155)], m["alloy"])
        stack("axle lock nut", [(0.033, r * 0.123), (0.043, r * 0.108)], m["steel"], 6)
        for j in range(9 if width > 0.2 else 8):
            a = 2 * pi * j / (9 if width > 0.2 else 8)
            bolt(
                "Hub cover screw",
                (x + r * 0.581 * sin(a), y + sign * (half + 0.014), z + r * 0.581 * cos(a)),
                (0, sign, 0),
                0.008,
                m["steel"],
                m["dark"],
                parent,
            )
        # Molded sidewall chevrons terminate just above the bead.
        vs = []
        fs = []
        for j in range(58):
            a = j * 2 * pi / 58
            st = len(vs)
            for d, rr, da in [
                (half * 0.993, r * 0.75, 0),
                (half * 0.993, r * 0.75, 0.012),
                (half * 0.945, r * 0.83, 0.034),
                (half * 0.945, r * 0.83, 0.018),
                (half * 1.025, r * 0.775, 0.015),
            ]:
                vs.append((x + rr * cos(a + da), y + sign * d, z + rr * sin(a + da)))
            fs.extend(tuple(st + i for i in f) for f in [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)])
        mesh(name + " | molded sidewall ribs", vs, fs, m["tire"], parent=parent)
