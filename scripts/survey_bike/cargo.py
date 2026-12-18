"""Frame-mounted recovery hoop and vertically removable survey equipment."""

from math import cos, sin, tau
from mathutils import Vector
from geometry import obj, box, loft, rod, turned, side, bolt, drive


def recovery_rail(m, rack):
    # Tangent-matched bends join two straight deck rails to the transverse grip.
    y = -0.194
    side_path = [Vector((0.485, y, 0.861)), Vector((0.813, y, 0.861))]

    def bend(c1, c2, end):
        start = side_path[-1]
        for i in range(1, 13):
            t = i / 12
            side_path.append(
                start * (1 - t) ** 3
                + Vector(c1) * (3 * t * (1 - t) ** 2)
                + Vector(c2) * (3 * t * t * (1 - t))
                + Vector(end) * t**3
            )

    bend((0.852, y, 0.861), (0.890, y, 0.878), (0.890, y, 0.924))
    side_path.append(Vector((0.890, y, 1.003)))
    bend((0.890, y, 1.035), (0.890, -0.168, 1.055), (0.890, -0.140, 1.055))
    path = side_path + [Vector((p.x, -p.y, p.z)) for p in reversed(side_path)]
    # Parallel-transported rings keep the paint map continuous around the bends.
    rings, distances = [], [0.0]
    radial = Vector((0, 0, 1))
    previous = Vector((1, 0, 0))
    count = 24
    for i, p in enumerate(path):
        tangent = (path[min(i + 1, len(path) - 1)] - path[max(0, i - 1)]).normalized()
        radial = previous.rotation_difference(tangent) @ radial
        across = tangent.cross(radial)
        rings.append(
            [
                p + 0.017 * (radial * cos(tau * j / count) + across * sin(tau * j / count))
                for j in range(count)
            ]
        )
        if i:
            distances.append(distances[-1] + (p - path[i - 1]).length)
        previous = tangent
    rail = loft("Continuous recovery hoop", rings, m["gold"], smooth=True, parent=rack)
    uv = rail.data.uv_layers.active.data
    for i in range(len(path) - 1):
        u, end = (d / distances[-1] for d in distances[i : i + 2])
        for j in range(count):
            poly = rail.data.polygons[1 + i * count + j]
            v, upper = j / count, (j + 1) / count
            for k, coord in zip(poly.loop_indices, ((u, v), (u, upper), (end, upper), (end, v))):
                uv[k].uv = coord
    for s in (-1, 1):
        for xx in (0.493, 0.801):
            box(
                "Rail anchor outrigger", (xx, s * 0.170, 0.839), (0.050, 0.083, 0.024), m["blue"], 0.006, rack
            )
            turned(
                "Rail saddle ferrule",
                [(0, 0.022), (0.005, 0.023), (0.025, 0.022)],
                (xx - 0.012, s * 0.194, 0.861),
                (1, 0, 0),
                m["steel"],
                24,
                True,
                0.001,
                rack,
            )


def build(m, root):
    rack = obj("Recovery deck")
    for s in (-1, 1):
        side(
            "Rear subframe gusset",
            [
                (0.307, 0.700),
                (0.362, 0.702),
                (0.545, 0.795),
                (0.758, 0.799),
                (0.799, 0.829),
                (0.521, 0.838),
                (0.398, 0.806),
            ],
            s * 0.098,
            s * 0.124,
            m["blue"],
            0.007,
            rack,
        )
        for x, z in ((0.389, 0.761), (0.514, 0.813), (0.746, 0.813)):
            bolt("Deck anchor", (x, s * 0.125, z), (0, s, 0), 0.008, m["alloy"], m["dark"], rack)
    box("Cargo bed casting", (0.681, 0, 0.831), (0.422, 0.321, 0.027), m["blue"], 0.009, rack)
    box("Removable dock plate", (0.681, 0, 0.850), (0.324, 0.241, 0.012), m["alloy"], 0.006, rack)
    for s in (-1, 1):
        for x in (0.548, 0.812):
            bolt("Dock fixing", (x, s * 0.101, 0.856), (0, 0, 1), 0.006, m["steel"], m["dark"], rack)
        box("Guide channel floor", (0.682, s * 0.069, 0.858), (0.260, 0.031, 0.008), m["steel"], 0.002, rack)
        for dy in (-0.014, 0.014):
            box(
                "Guide channel jaw",
                (0.682, s * 0.069 + dy, 0.869),
                (0.256, 0.006, 0.018),
                m["alloy"],
                0.002,
                rack,
            )
    box("Release latch body", (0.843, 0, 0.859), (0.053, 0.071, 0.027), m["steel"], 0.004, rack)
    box("Spring-loaded thumb paddle", (0.867, 0, 0.871), (0.046, 0.058, 0.010), m["gold"], 0.003, rack)
    for j in range(4):
        box("Thumb pad rib", (0.851 + 0.008 * j, 0, 0.878), (0.003, 0.042, 0.002), m["steel"], 0.0005, rack)
    recovery_rail(m, rack)
    case = obj("Sample case carrier")
    drive(case, "location", 2, root, "Sample case lift", "amount*0.265")
    cx = 0.677
    for s in (-1, 1):
        box("Pack-compatible runner", (cx, s * 0.069, 0.873), (0.248, 0.019, 0.022), m["steel"], 0.002, case)
    box("Structural base shoe", (cx, 0, 0.886), (0.281, 0.211, 0.014), m["steel"], 0.005, case)
    box("Molded lower shell", (cx, 0, 0.929), (0.300, 0.221, 0.085), m["blue"], 0.013, case)
    for dx in (-0.132, 0.132):
        for s in (-1, 1):
            box(
                "Shock-absorbing corner boot",
                (cx + dx, s * 0.097, 0.914),
                (0.048, 0.044, 0.050),
                m["rubber"],
                0.007,
                case,
            )
    box("Lid perimeter seal", (cx, 0, 0.968), (0.307, 0.225, 0.009), m["rubber"], 0.004, case)

    def octagon(z, l, w, c):
        return [
            (cx + x, y, z)
            for x, y in [
                (-l + c, -w),
                (l - c, -w),
                (l, -w + c),
                (l, w - c),
                (l - c, w),
                (-l + c, w),
                (-l, w - c),
                (-l, -w + c),
            ]
        ]

    loft(
        "Domed equipment lid",
        [
            octagon(0.972, 0.155, 0.113, 0.016),
            octagon(0.988, 0.155, 0.113, 0.016),
            octagon(1.014, 0.149, 0.107, 0.019),
            octagon(1.032, 0.132, 0.091, 0.023),
            octagon(1.036, 0.123, 0.082, 0.023),
        ],
        m["bone"],
        0.004,
        parent=case,
    )
    for dx in (-0.091, 0.091):
        for s in (-1, 1):
            box(
                "Vertical shell rib",
                (cx + dx, s * 0.109, 0.929),
                (0.028, 0.014, 0.083),
                m["steel"],
                0.004,
                case,
            )
            box(
                "Over-center buckle back",
                (cx + dx, s * 0.121, 0.967),
                (0.036, 0.011, 0.053),
                m["steel"],
                0.004,
                case,
            )
            box("Flip latch", (cx + dx, s * 0.129, 0.970), (0.028, 0.013, 0.035), m["bone"], 0.004, case)
            box(
                "Buckle lever recess",
                (cx + dx, s * 0.136, 0.973),
                (0.017, 0.002, 0.015),
                m["steel"],
                0.002,
                case,
            )
            rod(
                "Folded latch bail",
                (cx + dx - 0.013, s * 0.138, 0.961),
                (cx + dx + 0.013, s * 0.138, 0.961),
                0.0025,
                m["alloy"],
                parent=case,
            )
            rod(
                "Buckle pivot",
                (cx + dx - 0.018, s * 0.127, 0.949),
                (cx + dx + 0.018, s * 0.127, 0.949),
                0.005,
                m["alloy"],
                parent=case,
            )
        # Molded raised bands follow the faceted lid and lap over the seal.
        yz = [
            (-0.118, 0.974),
            (-0.118, 0.992),
            (-0.111, 1.017),
            (-0.09, 1.038),
            (-0.074, 1.043),
            (0.074, 1.043),
            (0.09, 1.038),
            (0.111, 1.017),
            (0.118, 0.992),
            (0.118, 0.974),
        ]
        loft(
            "Molded lid spine",
            [
                [
                    (cx + dx - 0.014, y, z),
                    (cx + dx - 0.014, y, z - 0.006),
                    (cx + dx + 0.014, y, z - 0.006),
                    (cx + dx + 0.014, y, z),
                ]
                for y, z in yz
            ],
            m["bone"],
            0.002,
            parent=case,
        )
    # Clip three vials to the near face, between the two flip latches.
    box("Vial carrier spine", (cx, -0.121, 0.930), (0.132, 0.024, 0.070), m["steel"], 0.005, case)
    for j in range(-1, 2):
        xx = cx + j * 0.042
        p = (xx, -0.143, 0.890)
        turned(
            "Sample vial",
            [(0, 0.015), (0.003, 0.018), (0.075, 0.018), (0.082, 0.015), (0.090, 0.015)],
            p,
            (0, 0, 1),
            m["alloy"],
            32,
            True,
            0.001,
            case,
        )
        turned(
            "Canvas retention sleeve",
            [(0.005, 0.018), (0.012, 0.020), (0.058, 0.020), (0.063, 0.019)],
            p,
            (0, 0, 1),
            m["canvas"],
            32,
            True,
            0.001,
            case,
        )
        turned(
            "Vial cap",
            [(0.080, 0.018), (0.083, 0.020), (0.097, 0.020), (0.099, 0.017)],
            p,
            (0, 0, 1),
            m["bone"],
            12,
            False,
            0.001,
            case,
        )
        turned(
            "Retention collar",
            [(0.055, 0.020), (0.058, 0.021), (0.062, 0.021)],
            p,
            (0, 0, 1),
            m["steel"],
            32,
            True,
            0,
            case,
        )
        turned(
            "Cap tamper band",
            [(0.082, 0.019), (0.084, 0.020), (0.086, 0.019)],
            p,
            (0, 0, 1),
            m["steel"],
            24,
            True,
            0,
            case,
        )
