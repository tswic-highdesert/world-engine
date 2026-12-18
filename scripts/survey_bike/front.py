"""Steering bridge, independent sliders, lighting and operator controls."""

from math import radians, sin, cos
from mathutils import Vector
from geometry import obj, turned, rod, tube, mesh, loft, box, bolt, drive
from wheels import wheel

RAKE = radians(25)
AXIS = Vector((sin(RAKE), 0, cos(RAKE)))
FRONT_X = -0.68
FRONT_R = 0.334
STROKE = 0.065


def headlamps(m, fixed):
    # Octagonal mouth and shoulder sections close the fairing down to the bridge.
    def section(x, y, z, w, h, cut):
        return [
            (x, y + a, z + b)
            for a, b in [
                (-w + cut, -h),
                (w - cut, -h),
                (w, -h + cut),
                (w, h - cut),
                (w - cut, h),
                (-w + cut, h),
                (-w, h - cut),
                (-w, -h + cut),
            ]
        ]

    rings = [
        section(x, 0, (low + high) / 2, w, (high - low) / 2, cut)
        for x, low, high, w, cut in [
            (-0.643, 0.731, 0.798, 0.143, 0.011),
            (-0.611, 0.730, 0.809, 0.156, 0.014),
            (-0.553, 0.746, 0.846, 0.151, 0.019),
            (-0.489, 0.776, 0.879, 0.136, 0.018),
            (-0.424, 0.806, 0.896, 0.121, 0.016),
            (-0.356, 0.855, 0.915, 0.090, 0.012),
        ]
    ]
    faces = [
        (i * 8 + j, i * 8 + (j + 1) % 8, (i + 1) * 8 + (j + 1) % 8, (i + 1) * 8 + j)
        for i in range(len(rings) - 1)
        for j in range(8)
    ]
    faces.append(tuple(range(8 * (len(rings) - 1), 8 * len(rings))))
    mesh(
        "Sealed headlamp binnacle",
        [v for ring in rings for v in ring],
        faces,
        m["steel"],
        0.003,
        parent=fixed,
    )

    for sign in (-1, 1):
        # Open half-face surrounds share the center seam. The reflector narrows
        # behind the rubber lip, putting its bright inner lens 10 mm inside.
        r = rings[0]
        center_low, center_high = (r[0][0], 0, r[0][2]), (r[5][0], 0, r[5][2])
        if sign < 0:
            outer = [
                r[0],
                center_low,
                (r[0][0], 0, 0.741),
                (r[0][0], 0, 0.788),
                center_high,
                r[5],
                r[6],
                r[7],
            ]
        else:
            outer = [
                center_low,
                r[1],
                r[2],
                r[3],
                r[4],
                center_high,
                (r[0][0], 0, 0.788),
                (r[0][0], 0, 0.741),
            ]

        def lens(x, w, h, cut):
            return section(x, sign * 0.068, 0.765, w, h, cut)

        layers = [
            outer,
            lens(-0.644, 0.062, 0.029, 0.008),
            lens(-0.640, 0.057, 0.025, 0.007),
            lens(-0.632, 0.045, 0.017, 0.005),
        ]
        for label, a, b, mat in zip(
            ("Cast lamp surround", "Lamp gaiter", "Halogen reflector"),
            layers,
            layers[1:],
            (m["steel"], m["rubber"], m["reflector"]),
        ):
            mesh(
                label, a + b, [(j, j + 8, 8 + (j + 1) % 8, (j + 1) % 8) for j in range(8)], mat, parent=fixed
            )
        inner = lens(-0.630, 0.024, 0.009, 0.004)
        mesh(
            "Fluted amber glass",
            layers[-1] + inner,
            [(j, j + 8, 8 + (j + 1) % 8, (j + 1) % 8) for j in range(8)],
            m["lamp"],
            parent=fixed,
        )
        mesh("Filament envelope", inner, [tuple(reversed(range(8)))], m["filament"], parent=fixed)
        for j in range(-3, 4):
            y = sign * 0.068 + j * 0.012
            rod(
                "Prismatic lens flute",
                (-0.6325, y, 0.750),
                (-0.6325, y, 0.780),
                0.0012,
                m["prism"],
                8,
                0,
                fixed,
            )


def build(m, root):
    fixed = obj("Steering assembly")
    for sign, label in [(-1, "Port"), (1, "Starboard")]:
        prop = label + " fork compression"
        mobile = obj(label + " slider", parent=fixed)
        for i in (0, 2):
            drive(mobile, "location", i, root, prop, f"amount*{STROKE * AXIS[i]}")
        wheel(label + " front wheel", FRONT_X, sign * 0.118, FRONT_R, 0.148, m, mobile)
        origin = Vector((FRONT_X, sign * 0.231, FRONT_R))

        def at(d):
            return origin + AXIS * d

        def part(name, profile, mat, parent=fixed):
            return turned(label + " | " + name, profile, origin, AXIS, m[mat], 32, True, 0.0006, parent)

        part(
            "axle forging",
            [
                (-0.034, 0.025),
                (-0.023, 0.035),
                (0.045, 0.038),
                (0.085, 0.032),
                (0.242, 0.026),
                (0.267, 0.031),
                (0.285, 0.031),
            ],
            "alloy",
            mobile,
        )
        rod(
            "Through axle",
            (FRONT_X, sign * 0.188, FRONT_R),
            (FRONT_X, sign * 0.241, FRONT_R),
            0.021,
            m["steel"],
            parent=mobile,
        )
        for d in (0.015, 0.054):
            bolt(
                "Pinch bolt",
                at(d) + Vector((0, sign * 0.033, 0)),
                (0, sign, 0),
                0.010,
                m["steel"],
                m["dark"],
                mobile,
            )
        part(
            "Lower pinch collar",
            [(-0.016, 0.034), (-0.013, 0.039), (0.014, 0.039), (0.021, 0.034)],
            "steel",
            mobile,
        )
        bolt(
            "Fork spindle plug",
            origin + Vector((0, sign * 0.039, 0)),
            (0, sign, 0),
            0.014,
            m["alloy"],
            m["dark"],
            mobile,
        )
        part("hard chrome stanchion", [(0.25, 0.020), (0.50, 0.020)], "alloy", mobile)
        boot_top = 0.451
        profile = [(0, 0.035), (0.009, 0.039)]
        for j in range(9):
            t = 0.009 + j * 0.018
            profile.extend([(t + 0.002, 0.035), (t + 0.006, 0.046), (t + 0.010, 0.047), (t + 0.016, 0.034)])
        profile.append((0.177, 0.033))
        boot = turned(label + " gaiter", profile, at(boot_top), -AXIS, m["rubber"], 40, True, 0, fixed)
        drive(boot, "scale", 2, root, prop, f"1-amount*{STROKE / 0.177}")
        part(
            "armored fork sleeve",
            [
                (0.447, 0.041),
                (0.456, 0.049),
                (0.472, 0.049),
                (0.48, 0.046),
                (0.572, 0.043),
                (0.591, 0.038),
                (0.595, 0.035),
            ],
            "bone",
        )
        for d, rad in ((0.445, 0.042), (0.59, 0.040), (0.638, 0.036), (0.681, 0.036)):
            part(
                "clamping collar",
                [(d, rad), (d + 0.005, rad + 0.002), (d + 0.014, rad + 0.002), (d + 0.018, rad)],
                "steel",
            )
        part("upper cartridge", [(0.59, 0.030), (0.702, 0.030), (0.712, 0.025)], "alloy")
        for d in (0.47, 0.56):
            bolt(
                "Sleeve keeper",
                at(d) + Vector((0, sign * 0.045, 0)),
                (0, sign, 0),
                0.006,
                m["steel"],
                m["dark"],
                fixed,
            )
    for d in (0.468, 0.650):
        x = FRONT_X + AXIS.x * d
        z = FRONT_R + AXIS.z * d
        outline = [
            (-0.035, -0.24),
            (0.019, -0.263),
            (0.061, -0.231),
            (0.052, -0.15),
            (0.119, -0.066),
            (0.119, 0.066),
            (0.052, 0.15),
            (0.061, 0.231),
            (0.019, 0.263),
            (-0.035, 0.24),
            (-0.028, 0.185),
            (0.021, 0.12),
            (0.026, -0.12),
            (-0.028, -0.185),
        ]
        loft(
            "Forged steering yoke",
            [[(x + u, y, z + dz) for u, y in outline] for dz in (-0.014, 0.014)],
            m["steel"],
            0.008,
            parent=fixed,
        )
        for s in (-1, 1):
            bolt(
                "Bridge cap screw",
                (x + 0.025, s * 0.216, z + 0.014),
                (0, 0, 1),
                0.009,
                m["alloy"],
                m["dark"],
                fixed,
            )
    rod("Steering stem", (-0.405, 0, 0.72), (-0.31, 0, 0.935), 0.045, m["steel"], parent=fixed)
    # Faceted headlight mask widens over the lamps, narrows into the bridge.
    sections = [
        (-0.649, 0.820, 0.154),
        (-0.606, 0.834, 0.171),
        (-0.53, 0.883, 0.159),
        (-0.451, 0.918, 0.127),
        (-0.422, 0.922, 0.113),
    ]
    rings = []
    for x, z, w in sections:
        rings.append(
            [
                (x, w * 0.84, z + 0.007),
                (x, w, z - 0.005),
                (x, w * 0.98, z - 0.034),
                (x, -w * 0.98, z - 0.034),
                (x, -w, z - 0.005),
                (x, -w * 0.84, z + 0.007),
            ]
        )
    loft("Pressed brow armor", rings, m["bone"], 0.009, parent=fixed)
    for x, z, w in ((-0.603, 0.841, 0.133), (-0.464, 0.920, 0.105)):
        for s in (-1, 1):
            bolt(
                "Brow countersunk fixing",
                (x, s * w, z),
                (-0.60, 0, 0.80),
                0.011,
                m["steel"],
                m["dark"],
                fixed,
            )
    headlamps(m, fixed)
    # Riser clamps, bar, switch pods and brake controls.
    for s in (-1, 1):
        rod(
            "Bar riser",
            (-0.359, s * 0.068, 0.925),
            (-0.362, s * 0.068, 0.984),
            0.020,
            m["alloy"],
            parent=fixed,
        )
        box("Split bar clamp", (-0.357, s * 0.068, 0.986), (0.048, 0.04, 0.038), m["steel"], 0.007, fixed)
        for dx in (-0.015, 0.015):
            bolt(
                "Riser fixing",
                (-0.357 + dx, s * 0.068, 1.004),
                (0, 0, 1),
                0.005,
                m["alloy"],
                m["dark"],
                fixed,
            )
    tube(
        "Taper-wall handlebar",
        [
            (-0.308, -0.356, 1.023),
            (-0.323, -0.228, 1.036),
            (-0.355, -0.16, 1.031),
            (-0.365, -0.104, 0.989),
            (-0.357, 0, 0.985),
            (-0.365, 0.104, 0.989),
            (-0.355, 0.16, 1.031),
            (-0.323, 0.228, 1.036),
            (-0.308, 0.356, 1.023),
        ],
        0.016,
        m["alloy"],
        fixed,
    )
    for s in (-1, 1):
        a = Vector((-0.322, s * 0.238, 1.036))
        b = Vector((-0.308, s * 0.366, 1.022))
        v = (b - a).normalized()
        rod("Bar grip", a, b, 0.021, m["rubber"], parent=fixed)
        for j in range(10):
            pos = a + v * (0.015 + j * 0.011)
            rod("Molded grip ribs", pos, pos + v * 0.005, 0.0228, m["rubber"], 24, 0.001, fixed)
        rod("Bar-end weight", b, b + v * 0.007, 0.019, m["steel"], parent=fixed)
        turned(
            "Switchgear housing",
            [(0, 0.019), (0.006, 0.024), (0.024, 0.025), (0.035, 0.020)],
            a - v * 0.030,
            v,
            m["steel"],
            12,
            True,
            0.001,
            fixed,
        )
        rocker = box(
            "Thumb rocker",
            a - v * 0.015 + Vector((0.020, 0, 0.004)),
            (0.009, 0.017, 0.012),
            m["rubber"],
            0.003,
            fixed,
        )
        rocker.rotation_euler.y = 0.30
        rod(
            "Brake lever perch",
            (-0.377, s * 0.214, 1.037),
            (-0.334, s * 0.218, 1.036),
            0.012,
            m["steel"],
            parent=fixed,
        )
        if s > 0:
            base = Vector((-0.360, 0.217, 1.038))
            turned(
                "Master cylinder",
                [(0, 0.017), (0.004, 0.020), (0.020, 0.018)],
                base,
                (0, 0, 1),
                m["alloy"],
                12,
                True,
                0.001,
                fixed,
            )
            turned(
                "Reservoir cap",
                [(0, 0.019), (0.004, 0.019), (0.006, 0.016)],
                base + Vector((0, 0, 0.020)),
                (0, 0, 1),
                m["steel"],
                12,
                True,
                0.001,
                fixed,
            )
        points = [
            (-0.377, s * 0.214, 1.037),
            (-0.394, s * 0.236, 1.037),
            (-0.401, s * 0.264, 1.026),
            (-0.391, s * 0.316, 1.016),
            (-0.384, s * 0.355, 1.008),
        ]
        tube("Forged brake lever", points, 0.006, m["alloy"], fixed)
        turned(
            "Lever ball",
            [(0, 0.003), (0.002, 0.008), (0.008, 0.009), (0.013, 0.005)],
            points[-1],
            (0, s, 0),
            m["alloy"],
            20,
            True,
            0,
            fixed,
        )
        tube(
            "Braided brake line",
            [
                (-0.38, s * 0.212, 1.046),
                (-0.427, s * 0.203, 0.997),
                (-0.43, s * 0.168, 0.94),
                (-0.461, s * 0.201, 0.86),
                (-0.505, s * 0.204, 0.755),
            ],
            0.0046,
            m["rubber"],
            fixed,
        )
        lower = tube(
            "Brake hose service loop",
            [
                (-0.505, s * 0.204, 0.755),
                (-0.539, s * 0.188, 0.688),
                (-0.583, s * 0.196, 0.606),
                (-0.620, s * 0.223, 0.521),
                (-0.648, s * 0.244, 0.443),
                (-0.670, s * 0.250, 0.376),
            ],
            0.0046,
            m["rubber"],
            fixed,
        )
        lower.shape_key_add(name="Unloaded")
        key = lower.shape_key_add(name="Compressed loop")
        for i, point in enumerate(key.data):
            delta = AXIS * STROKE * min(1, i / 4)
            point.co += delta
            point.handle_left += delta
            point.handle_right += delta
        driver = key.driver_add("value").driver
        var = driver.variables.new()
        var.name = "stroke"
        var.targets[0].id = root
        var.targets[0].data_path = '["' + ("Port" if s < 0 else "Starboard") + ' fork compression"]'
        driver.expression = "stroke"
        tube(
            "Control harness",
            [
                (-0.329, s * 0.230, 1.035),
                (-0.324, s * 0.153, 0.999),
                (-0.324, s * 0.10, 0.955),
                (-0.340, s * 0.112, 0.899),
                (-0.347, s * 0.122, 0.847),
                (-0.338, s * 0.122, 0.799),
            ],
            0.004,
            m["rubber"],
            fixed,
        )
        turned(
            "Headstock harness grommet",
            [(0, 0.010), (0.004, 0.012), (0.008, 0.010)],
            (-0.338, s * 0.122, 0.794),
            (-0.18, 0, 0.98),
            m["rubber"],
            20,
            True,
            0.001,
            fixed,
        )
    box("Instrument pod", (-0.387, 0, 1.003), (0.074, 0.092, 0.039), m["steel"], 0.009, fixed)
    box("Smoked instrument window", (-0.386, 0, 1.024), (0.058, 0.074, 0.005), m["dark"], 0.004, fixed)
    for j in range(5):
        box(
            "Charge segment",
            (-0.38, -0.024 + j * 0.009, 1.027),
            (0.017, 0.006, 0.001),
            m["screen"],
            0.0004,
            fixed,
        )
