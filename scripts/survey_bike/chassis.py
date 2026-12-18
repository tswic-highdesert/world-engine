"""Monocoque, removable service doors, sprung drivetrain and leather saddle."""

from math import cos, sin, pi
from mathutils import Vector
from geometry import mesh, obj, box, side, turned, rod, tube, loft, bolt, drive
from wheels import wheel


def body(m, root):
    fixed = obj("Monocoque and fittings")

    def housing(name, sections, mat, bevel):
        rings = []
        for x, low, high, w in sections:
            rings.append(
                [
                    (x, -w * 0.74, low),
                    (x, w * 0.74, low),
                    (x, w, low + 0.044),
                    (x, w, high - 0.039),
                    (x, w * 0.80, high),
                    (x, -w * 0.80, high),
                    (x, -w, high - 0.039),
                    (x, -w, low + 0.044),
                ]
            )
        return loft(name, rings, mat, bevel, parent=fixed)

    housing(
        "Main alloy casting",
        [
            (-0.413, 0.660, 0.755, 0.128),
            (-0.328, 0.595, 0.808, 0.157),
            (-0.286, 0.322, 0.835, 0.164),
            (-0.273, 0.235, 0.857, 0.171),
            (-0.18, 0.228, 0.85, 0.179),
            (-0.069, 0.231, 0.754, 0.174),
            (0.165, 0.259, 0.742, 0.169),
            (0.239, 0.314, 0.764, 0.157),
            (0.285, 0.46, 0.795, 0.146),
            (0.331, 0.620, 0.824, 0.126),
            (0.468, 0.774, 0.852, 0.115),
        ],
        m["blue"],
        0.009,
    )
    outline = [
        (-0.309, 0.294),
        (-0.308, 0.454),
        (-0.243, 0.651),
        (-0.177, 0.697),
        (0.159, 0.705),
        (0.225, 0.675),
        (0.292, 0.547),
        (0.267, 0.440),
        (0.212, 0.327),
        (0.13, 0.29),
        (-0.26, 0.248),
    ]
    for s in (-1, 1):
        side("Faceted load-bearing cheek", outline, s * 0.141, s * 0.186, m["blue"], 0.014, fixed)
        door = [
            (-0.194, 0.332),
            (-0.170, 0.543),
            (-0.121, 0.623),
            (0.137, 0.646),
            (0.191, 0.612),
            (0.211, 0.527),
            (0.161, 0.384),
            (0.114, 0.348),
            (-0.141, 0.308),
        ]
        side("Battery door weather seal", door, s * 0.182, s * 0.196, m["rubber"], 0.008, fixed)
        side("Swappable ceramic battery door", door, s * 0.194, s * 0.215, m["bone"], 0.015, fixed)
        for x, z in [(-0.145, 0.357), (-0.123, 0.584), (0.126, 0.612), (0.164, 0.543), (0.117, 0.385)]:
            bolt("Captive door screw", (x, s * 0.215, z), (0, s, 0), 0.008, m["steel"], m["dark"], fixed)
        box("Field latch base", (-0.168, s * 0.222, 0.451), (0.069, 0.018, 0.074), m["steel"], 0.006, fixed)
        box("Cast draw latch", (-0.181, s * 0.236, 0.458), (0.042, 0.019, 0.062), m["alloy"], 0.006, fixed)
        for z in (0.427, 0.486):
            rod(
                "Hinge knuckle",
                (-0.208, s * 0.237, z),
                (-0.155, s * 0.237, z),
                0.007,
                m["steel"],
                parent=fixed,
            )
        intake = [
            (-0.303, 0.335),
            (-0.299, 0.443),
            (-0.227, 0.469),
            (-0.222, 0.454),
            (-0.226, 0.349),
            (-0.241, 0.326),
        ]
        side("Louver recess", intake, s * 0.183, s * 0.191, m["dark"], 0.004, fixed)
        for j in range(6):
            z = 0.343 + j * 0.018
            side(
                "Louver blade",
                [(-0.295, z), (-0.235, z + 0.012), (-0.233, z + 0.021), (-0.294, z + 0.009)],
                s * 0.191,
                s * 0.197,
                m["steel"],
                0.002,
                fixed,
            )
        for x, z in [
            (-0.291, 0.301),
            (-0.285, 0.477),
            (-0.223, 0.637),
            (0.207, 0.637),
            (0.235, 0.476),
            (0.160, 0.317),
            (-0.324, 0.751),
        ]:
            bolt(
                "Casting screw",
                (x, s * (0.166 if z > 0.72 else 0.185), z),
                (0, s, 0),
                0.008,
                m["alloy"],
                m["dark"],
                fixed,
            )
        # The pin passes through a thickened, triangular ear cast into each cheek.
        side(
            "Headstock reinforcement",
            [
                (-0.322, 0.611),
                (-0.306, 0.648),
                (-0.248, 0.662),
                (-0.206, 0.638),
                (-0.242, 0.591),
                (-0.290, 0.578),
                (-0.314, 0.588),
            ],
            s * 0.132,
            s * 0.182,
            m["blue"],
            0.006,
            fixed,
        )
        turned(
            "Steering pivot boss",
            [(0, 0.031), (0.009, 0.029), (0.013, 0.022)],
            (-0.292, s * 0.180, 0.610),
            (0, s, 0),
            m["blue"],
            32,
            True,
            0.001,
            fixed,
        )
    rod(
        "Headstock cross-pin",
        (-0.292, -0.197, 0.610),
        (-0.292, 0.197, 0.610),
        0.017,
        m["alloy"],
        24,
        0.001,
        fixed,
    )
    housing(
        "Pressed belly pan",
        [
            (-0.304, 0.379, 0.445, 0.122),
            (-0.288, 0.254, 0.324, 0.145),
            (-0.258, 0.207, 0.27, 0.165),
            (0.077, 0.21, 0.265, 0.157),
            (0.209, 0.269, 0.324, 0.13),
        ],
        m["alloy"],
        0.005,
    )
    for s in (-1, 1):
        for x, z in ((-0.278, 0.257), (-0.25, 0.244), (-0.113, 0.244), (0.05, 0.246)):
            bolt(
                "Skid plate rivet",
                (x, s * (0.159 if x > -0.3 else 0.148), z),
                (0, s, 0),
                0.007,
                m["steel"],
                m["dark"],
                fixed,
            )
    for x in (-0.235, -0.143, -0.052, 0.04):
        box("Replaceable skid runner", (x, 0, 0.212), (0.035, 0.219, 0.018), m["steel"], 0.005, fixed)
    box("Charge port neck", (-0.247, 0, 0.851), (0.138, 0.124, 0.017), m["rubber"], 0.008, fixed)
    box("Charge port cover", (-0.247, 0, 0.863), (0.125, 0.113, 0.021), m["blue"], 0.008, fixed)
    for s in (-1, 1):
        box("Folding peg clevis", (-0.019, s * 0.189, 0.302), (0.075, 0.053, 0.052), m["steel"], 0.006, fixed)
        rod(
            "Peg hinge pin",
            (-0.057, s * 0.204, 0.306),
            (0.022, s * 0.204, 0.306),
            0.010,
            m["alloy"],
            parent=fixed,
        )
        # Open serrated platform with a real mud-shedding center.
        for dx in (-0.029, 0.029):
            box(
                "Peg longitudinal flange",
                (-0.019 + dx, s * 0.257, 0.302),
                (0.012, 0.102, 0.018),
                m["alloy"],
                0.002,
                fixed,
            )
            for j in range(6):
                yy = s * (0.216 + j * 0.016)
                side(
                    "Peg tooth",
                    [(-0.025 + dx, 0.31), (-0.013 + dx, 0.31), (-0.019 + dx, 0.321)],
                    yy - 0.003,
                    yy + 0.003,
                    m["alloy"],
                    0.0007,
                    fixed,
                )
        for yy in (0.216, 0.258, 0.307):
            box("Peg crosspiece", (-0.019, s * yy, 0.302), (0.061, 0.010, 0.017), m["steel"], 0.002, fixed)
    # Stand geometry uses hinge-local coordinates, so the shoe follows the leg.
    anchor = (-0.152, -0.16, 0.246)
    box("Stand mounting lug", anchor, (0.077, 0.068, 0.051), m["steel"], 0.008, fixed)
    kick = obj("Port kickstand hinge", parent=fixed)
    kick.location = anchor
    drive(kick, "rotation_euler", 1, root, "Kickstand deploy", "amount*1.28")
    rod("Forged stand leg", (0, 0, 0), (0.244, -0.068, -0.033), 0.013, m["alloy"], parent=kick)
    rod("Stand collar", (0.019, -0.005, -0.003), (0.075, -0.022, -0.012), 0.020, m["steel"], parent=kick)
    shoe = box("Wide mud foot", (0.238, -0.067, -0.027), (0.021, 0.072, 0.066), m["steel"], 0.007, kick)
    shoe.rotation_euler.y = 0.29
    bolt("Kickstand hinge pin", (-0.152, -0.199, 0.247), (0, -1, 0), 0.014, m["alloy"], m["dark"], fixed)
    saddle(m, fixed)
    return fixed


def saddle(m, fixed):
    # Interpolate the seat pan profile. The outer quilt follows the molded
    # foam, including six shallow pressed channels across the rider pocket.
    from math import exp

    sections = [
        (-0.183, 0.055, 0.847, 0.856),
        (-0.153, 0.111, 0.816, 0.855),
        (-0.095, 0.138, 0.75, 0.828),
        (-0.010, 0.145, 0.721, 0.792),
        (0.100, 0.155, 0.714, 0.783),
        (0.212, 0.155, 0.727, 0.797),
        (0.327, 0.138, 0.77, 0.831),
        (0.416, 0.107, 0.813, 0.855),
        (0.455, 0.063, 0.834, 0.858),
        (0.467, 0.030, 0.847, 0.854),
    ]

    def station(x):
        i = next((i for i in range(len(sections) - 1) if x <= sections[i + 1][0]), len(sections) - 2)
        a, b = sections[i : i + 2]
        prev = sections[max(0, i - 1)]
        nex = sections[min(len(sections) - 1, i + 2)]
        length = b[0] - a[0]
        t = (x - a[0]) / length

        def interp(k):
            slope_a = length * (b[k] - prev[k]) / (b[0] - prev[0])
            slope_b = length * (nex[k] - a[k]) / (nex[0] - a[0])
            return (
                (2 * t**3 - 3 * t * t + 1) * a[k]
                + (t**3 - 2 * t * t + t) * slope_a
                + (-2 * t**3 + 3 * t * t) * b[k]
                + (t**3 - t * t) * slope_b
            )

        return (
            interp(1),
            interp(2),
            interp(3) + 0.013 * sin(pi * (x - sections[0][0]) / (sections[-1][0] - sections[0][0])),
        )

    def crown(x, t, frac):
        shoulder = abs(frac)
        channel = sum(
            exp(-(((x - (j * 0.057 - 0.026 + 0.009 * (1 - frac * frac))) / 0.0042) ** 2)) for j in range(6)
        )
        return t + 0.010 * (1 - frac**2) - 0.008 * shoulder**8 - 0.0035 * channel * max(0, 1 - shoulder**5)

    def point(x, f):
        w, b, t = station(x)
        return (x, w * f, crown(x, t, f))

    rings = []
    n = 179
    xs = [sections[0][0] + (sections[-1][0] - sections[0][0]) * i / n for i in range(n + 1)]
    for x in xs:
        w, b, t = station(x)
        rings.append(
            [(x, -w * 0.81, b), (x, w * 0.81, b), (x, w * 0.96, b + 0.004), (x, w, t - 0.019)]
            + [point(x, j / 10) for j in range(10, -11, -1)]
            + [(x, -w, t - 0.019), (x, -w * 0.96, b + 0.004)]
        )
    loft("Oil-tanned saddle", rings, m["leather"], 0, True, fixed)
    for s in (-1, 1):
        pts = [(x, s * station(x)[0], station(x)[2] - 0.017) for x in xs[::2] + [xs[-1]]]
        tube("Rolled saddle welt", pts, 0.0032, m["welt"], fixed, False)
        for j in range(54):
            x = xs[0] + 0.003 + j * 0.0119
            a = Vector(point(x, 0.885 * s))
            b = Vector(point(x + 0.007, 0.885 * s))
            a.z += 0.001
            b.z += 0.001
            rod("Saddle lockstitch", a, b, 0.00085, m["thread"], 6, 0, fixed)


def rear(m, fixed):
    x, z = 0.68, 0.38
    wheel("Rear wheel", x, 0, z, 0.30, m, fixed)
    for s in (-1, 1):
        arm = [
            (0.173, 0.389),
            (0.174, 0.492),
            (0.222, 0.522),
            (0.297, 0.508),
            (0.395, 0.454),
            (0.627, 0.432),
            (0.701, 0.427),
            (0.733, 0.398),
            (0.723, 0.354),
            (0.680, 0.33),
            (0.58, 0.350),
            (0.39, 0.365),
            (0.275, 0.379),
            (0.231, 0.361),
        ]
        side("Cast trailing arm", arm, s * 0.161, s * 0.194, m["blue"], 0.010, fixed)
        side(
            "Arm reinforcing web",
            [(0.257, 0.466), (0.302, 0.481), (0.410, 0.428), (0.610, 0.411), (0.620, 0.390), (0.40, 0.394)],
            s * 0.19,
            s * 0.200,
            m["blue"],
            0.004,
            fixed,
        )
        for xx, zz, r in ((0.217, 0.443, 0.051), (0.68, 0.38, 0.040)):
            turned(
                "Suspension pivot bearing",
                [(0, r), (0.012, r), (0.016, r * 0.78)],
                (xx, s * 0.190, zz),
                (0, s, 0),
                m["alloy"],
                48,
                True,
                0.001,
                fixed,
            )
            turned(
                "Axle castellated nut",
                [(0, r * 0.50), (0.012, r * 0.47)],
                (xx, s * 0.206, zz),
                (0, s, 0),
                m["steel"],
                6,
                False,
                0.001,
                fixed,
            )
        side(
            "Upper damper clevis",
            [
                (0.187, 0.705),
                (0.197, 0.735),
                (0.251, 0.729),
                (0.281, 0.709),
                (0.279, 0.687),
                (0.26, 0.675),
                (0.229, 0.692),
            ],
            s * 0.137,
            s * 0.164,
            m["blue"],
            0.006,
            fixed,
        )
        bolt("Upper shock eye pin", (0.259, s * 0.165, 0.701), (0, s, 0), 0.013, m["alloy"], m["dark"], fixed)
        a = Vector((0.349, s * 0.148, 0.436))
        b = Vector((0.259, s * 0.146, 0.701))
        d = (b - a).normalized()
        rod("Damper piston", a, b, 0.013, m["alloy"], parent=fixed)
        rod("Shock reservoir", a + d * 0.10, b - d * 0.019, 0.022, m["steel"], parent=fixed)
        u = d.cross(Vector((0, 1, 0))).normalized()
        v = d.cross(u)
        pts = []
        for i in range(219):
            t = i / 218
            pts.append(
                a + d * (0.032 + (0.213 * t)) + 0.030 * (u * cos(2 * pi * 8 * t) + v * sin(2 * pi * 8 * t))
            )
        tube("Helical load spring", pts, 0.0056, m["alloy"], fixed, False)
        for offset in (0.028, 0.248):
            rod("Spring seat", a + d * offset, a + d * (offset + 0.009), 0.038, m["steel"], parent=fixed)
    # Stamped fender follows the radial crown, with a turned-down side lip.
    angles = [a * pi / 180 for a in range(25, 163, 2)]
    profile = [
        (-0.17, 0.350),
        (-0.166, 0.371),
        (-0.145, 0.383),
        (-0.112, 0.396),
        (-0.068, 0.405),
        (0, 0.408),
        (0.068, 0.405),
        (0.112, 0.396),
        (0.145, 0.383),
        (0.166, 0.371),
        (0.17, 0.350),
    ]

    def guard_point(a, y, radius):
        # A longer central tongue shields both shocks. Scalloped shoulders
        # preserve space for the coil springs alongside the front lip.
        blend = max(0, min(1, (abs(y) - 0.060) / 0.049))
        blend = blend * blend * (3 - 2 * blend)
        angle = a - max(0, a - 143 * pi / 180) * blend * 0.80
        return (x + radius * cos(angle), y, z + radius * sin(angle))

    section = profile + [(y, r - 0.008) for y, r in reversed(profile)]
    rings = [[guard_point(a, y, r + 0.006) for y, r in section] for a in angles]
    n = len(section)
    faces = [
        (i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j)
        for i in range(len(rings) - 1)
        for j in range(n)
    ]
    for j in range(len(profile) - 1):
        cap = (j, j + 1, n - 2 - j, n - 1 - j)
        faces.append(tuple(reversed(cap)))
        faces.append(tuple(n * (len(rings) - 1) + k for k in cap))
    mesh(
        "Crown-formed rear mudguard",
        [v for ring in rings for v in ring],
        faces,
        m["bone"],
        0.0025,
        parent=fixed,
    )
    for s in (-1, 1):
        for yy, rr in ((0.091, 0.406), (0.153, 0.385)):
            tube(
                "Stamped mudguard bead",
                [guard_point(a, s * yy, rr) for a in angles[2:-2]],
                0.0032,
                m["bone"],
                fixed,
                False,
            )
        for deg in (35, 59, 91, 121, 142):
            a = deg * pi / 180
            bolt(
                "Fender lip rivet",
                (x + 0.363 * cos(a), s * 0.168, z + 0.363 * sin(a)),
                (0, s, 0),
                0.007,
                m["steel"],
                m["dark"],
                fixed,
            )
        for xx, top in ((0.539, 0.817), (0.762, 0.823)):
            # The web meets the crown at its inboard shoulder and laps the subframe.
            radius = 0.402
            foot = z + (radius**2 - (xx - x) ** 2) ** 0.5
            side(
                "Inner fender mounting web",
                [
                    (xx - 0.020, foot - 0.003),
                    (xx + 0.020, foot - 0.003),
                    (xx + 0.011, top),
                    (xx - 0.012, top),
                ],
                s * 0.094,
                s * 0.110,
                m["steel"],
                0.003,
                fixed,
            )
    tail = box("Tail lamp housing", (1.044, 0, 0.540), (0.026, 0.135, 0.054), m["steel"], 0.007, fixed)
    tail.rotation_euler.y = -0.45
    rod("Tail bracket", (1.042, 0, 0.548), (1.043, 0, 0.566), 0.022, m["steel"], parent=fixed)
    box("Tail red glass", (1.056, 0, 0.545), (0.009, 0.109, 0.027), m["red"], 0.005, fixed)
