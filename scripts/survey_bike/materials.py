"""Packed portable PBR maps, with an additional position-sensitive Cycles finish."""

from pathlib import Path
from tempfile import TemporaryDirectory
import struct
import zlib
import bpy
import numpy as np

SIZE = 512
rng = np.random.default_rng(9671)
y, x = np.mgrid[:SIZE, :SIZE]


def noise(n):
    field = rng.random((n, n))
    px = x * n / SIZE
    py = y * n / SIZE
    ix, iy = px.astype(int), py.astype(int)
    fx, fy = px - ix, py - iy
    fx = fx * fx * (3 - 2 * fx)
    fy = fy * fy * (3 - 2 * fy)
    return ((1 - fx) * field[iy, ix] + fx * field[iy, (ix + 1) % n]) * (1 - fy) + (
        (1 - fx) * field[(iy + 1) % n, ix] + fx * field[(iy + 1) % n, (ix + 1) % n]
    ) * fy


def image(name, data, linear=False):
    def chunk(kind, content):
        return (
            struct.pack(">I", len(content))
            + kind
            + content
            + struct.pack(">I", zlib.crc32(kind + content) & 0xFFFFFFFF)
        )

    buf = np.clip(data, 0, 255).astype("uint8")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / (name + ".png")
        path.write_bytes(
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", SIZE, SIZE, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"".join(b"\0" + r.tobytes() for r in buf), 6))
            + chunk(b"IEND", b"")
        )
        result = bpy.data.images.load(str(path))
        if linear:
            result.colorspace_settings.name = "Non-Color"
        result.pack()
        result.filepath = "//" + path.name
        return result


PORTABLE = []


def finish(name, rgb, rough, metallic, kind, grip_wear=False):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = tuple((v / 255) ** 2.2 for v in rgb) + (1,)
    mat.use_nodes = True
    tree = mat.node_tree
    p = tree.nodes.get("Principled BSDF")
    if grip_wear:
        p.inputs["Specular IOR Level"].default_value = 0.24
    if kind == "leather":
        p.inputs["Specular IOR Level"].default_value = 0.20
    new = tree.nodes.new
    link = tree.links.new
    broad, med, grain = noise(5), noise(31), noise(115)
    fine = rng.random((SIZE, SIZE))
    damage = np.maximum(0, (med * 0.47 + grain * 0.28 + fine * 0.25 - 0.70) * 6)
    cuts = np.zeros_like(fine)
    for _ in range(115 if kind in ("paint", "steel", "leather") else 35):
        a, b = rng.integers(0, SIZE, 2)
        length = rng.integers(3, 35)
        angle = rng.normal(0.35, 0.75)
        t = np.arange(length * 2) * 0.5
        cuts[(b + t * np.sin(angle)).astype(int) % SIZE, (a + t * np.cos(angle)).astype(int) % SIZE] = (
            rng.uniform(0.15, 0.7)
        )
    wear = np.clip(damage + cuts, 0, 1)
    base = (
        np.array(rgb)[None, None, :] * (0.78 + 0.27 * broad + 0.12 * grain + 0.06 * (fine - 0.5))[:, :, None]
    )
    worn = {
        "paint": [135, 124, 101],
        "steel": [146, 136, 116],
        "leather": [139, 89, 53],
        "rubber": [81, 75, 62],
        "cloth": [138, 126, 100],
    }[kind]
    strength = {"paint": 0.85, "steel": 0.53, "leather": 0.5, "rubber": 0.31, "cloth": 0.36}[kind]
    if grip_wear:
        # Rail UV runs tip to tip. Two islands of chipped paint on the upper rear grip.
        u, v = x / SIZE, 1 - y / SIZE
        rubbing = np.maximum(
            1 - ((u - 0.45) / 0.054) ** 2 - ((v - 0.16) / 0.22) ** 2,
            1 - ((u - 0.55) / 0.047) ** 2 - ((v - 0.29) / 0.24) ** 2,
        )
        wear = np.maximum(
            wear * 0.48, np.clip((rubbing + 1.9 * (med - 0.5) + 0.9 * (grain - 0.5) - 0.47) * 4, 0, 1)
        )
        worn = [45, 42, 37]
        strength = 0.94
    coef = (wear * strength)[:, :, None]
    col = image(name + " color", base * (1 - coef) + np.array(worn) * coef)
    micro = grain * 0.62 + fine * 0.25 + med * 0.13 - cuts * 0.65
    if kind == "leather":
        micro += 0.15 * np.sin(2 * np.pi * (x * 38 / SIZE + broad * 1.5 + med * 0.2))
    dx = (np.roll(micro, -1, 1) - np.roll(micro, 1, 1)) * 0.73
    dy = (np.roll(micro, -1, 0) - np.roll(micro, 1, 0)) * 0.73
    normal = np.dstack((-dx, dy, np.ones_like(dx)))
    normal /= np.linalg.norm(normal, axis=2)[:, :, None]
    norm = image(name + " normal", (normal * 0.5 + 0.5) * 255, True)
    rm = np.dstack(
        (
            np.ones_like(fine),
            np.clip(rough + 0.23 * (med - 0.5) + 0.18 * (grain - 0.5) - cuts * 0.14, 0, 1),
            np.clip(metallic + wear * (0.46 if kind == "paint" else 0), 0, 1),
        )
    )
    orm = image(name + " rough metal", rm * 255, True)

    def tex(im):
        node = new("ShaderNodeTexImage")
        node.image = im
        return node.outputs["Color"]

    raw = tex(col)
    split = new("ShaderNodeSeparateColor")
    link(tex(orm), split.inputs[0])
    link(split.outputs["Green"], p.inputs["Roughness"])
    link(split.outputs["Blue"], p.inputs["Metallic"])
    nm = new("ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = 0.58
    link(tex(norm), nm.inputs["Color"])
    # Pointiness distinguishes cast edges. Break the wear with object-space
    # noise, then layer trapped grease and road dirt by scene height.
    geo = new("ShaderNodeNewGeometry")

    def mathop(op, a, b):
        n = new("ShaderNodeMath")
        n.operation = op
        for socket, value in zip(n.inputs, (a, b)):
            if isinstance(value, (float, int)):
                socket.default_value = value
            else:
                link(value, socket)
        return n.outputs[0]

    def mix(a, b, fac):
        n = new("ShaderNodeMixRGB")
        link(fac, n.inputs[0])
        link(a, n.inputs[1])
        n.inputs[2].default_value = b
        return n.outputs[0]

    noise_node = new("ShaderNodeTexNoise")
    noise_node.inputs["Scale"].default_value = 110
    noise_node.inputs["Detail"].default_value = 3.5
    link(geo.outputs["Position"], noise_node.inputs[0])
    fleck = noise_node.outputs["Fac"]
    surface = raw
    if kind in ("paint", "steel"):
        edge = mathop("MAXIMUM", 0, mathop("SUBTRACT", geo.outputs["Pointiness"], 0.51))
        surface = mix(
            raw,
            (0.32, 0.26, 0.17, 1),
            mathop(
                "MULTIPLY",
                mathop("MULTIPLY", edge, 13),
                mathop("MAXIMUM", 0, mathop("SUBTRACT", fleck, 0.35)),
            ),
        )
    ao = new("ShaderNodeAmbientOcclusion")
    ao.inputs["Distance"].default_value = 0.044
    surface = mix(
        surface, (0.025, 0.019, 0.014, 1), mathop("MULTIPLY", 0.43, mathop("SUBTRACT", 1, ao.outputs["AO"]))
    )
    xyz = new("ShaderNodeSeparateXYZ")
    link(geo.outputs["Position"], xyz.inputs[0])
    soil = mathop("MAXIMUM", 0, mathop("SUBTRACT", 0.65, xyz.outputs["Z"]))
    spot = mathop("MAXIMUM", 0, mathop("SUBTRACT", fleck, 0.40))
    surface = mix(surface, (0.12, 0.085, 0.052, 1), mathop("MULTIPLY", mathop("MULTIPLY", soil, spot), 1.65))
    link(surface, p.inputs["Base Color"])
    cells = new("ShaderNodeTexVoronoi")
    cells.inputs["Scale"].default_value = 980
    link(geo.outputs["Position"], cells.inputs[0])
    bump = new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.00018
    bump.inputs["Strength"].default_value = 0.18
    link(cells.outputs["Distance"], bump.inputs["Height"])
    link(nm.outputs[0], bump.inputs["Normal"])
    link(bump.outputs[0], p.inputs["Normal"])
    # Group upstream nodes by dependency depth for an editable shader graph.
    levels = {}

    def walk(node, depth):
        if depth <= levels.get(node, -1):
            return
        levels[node] = depth
        for socket in node.inputs:
            for edge in socket.links:
                walk(edge.from_node, depth + 1)

    walk(tree.nodes.get("Material Output"), 0)
    for depth in set(levels.values()):
        row = 0
        for node in (n for n in levels if levels[n] == depth):
            node.location = (-depth * 255, -row)
            row += 520 if node.type in ("BSDF_PRINCIPLED", "TEX_IMAGE") else 300
    PORTABLE.append((tree, p, raw, nm.outputs[0]))
    return mat


def simple(name, col, metal, rough, glow=0):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*col, 1)
    m.use_nodes = True
    p = m.node_tree.nodes.get("Principled BSDF")
    for key, val in [
        ("Base Color", (*col, 1)),
        ("Metallic", metal),
        ("Roughness", rough),
        ("Emission Color", (*col, 1)),
        ("Emission Strength", glow),
    ]:
        p.inputs[key].default_value = val
    return m


def palette():
    return dict(
        blue=finish("01 | North Sea enamel", (49, 69, 78), 0.45, 0.36, "paint"),
        bone=finish("02 | Limestone enamel", (198, 182, 150), 0.45, 0.28, "paint"),
        gold=finish("03 | Rescue ochre", (190, 137, 15), 0.57, 0.36, "paint", grip_wear=True),
        tire=finish("04 | Volcanized tread", (45, 44, 41), 0.84, 0.02, "rubber"),
        rubber=finish("05 | Graphite elastomer", (39, 41, 39), 0.63, 0.02, "rubber"),
        steel=finish("06 | Blackened iron", (67, 68, 64), 0.44, 0.76, "steel"),
        alloy=finish("07 | Bead blasted alloy", (152, 145, 127), 0.36, 0.78, "steel"),
        leather=finish("08 | Oiled saddle hide", (76, 45, 30), 0.60, 0.02, "leather"),
        canvas=finish("09 | Field canvas", (102, 91, 66), 0.81, 0.02, "cloth"),
        dark=simple("Socket shadow", (0.012, 0.014, 0.013), 0.45, 0.59),
        thread=simple("Saddle thread", (0.23, 0.14, 0.069), 0.05, 0.66),
        welt=simple("Rolled hide piping", (0.074, 0.032, 0.016), 0, 0.45),
        reflector=simple("Ambered reflector", (0.57, 0.26, 0.060), 0.82, 0.22, 0.25),
        lamp=simple("Halogen filament glass", (0.96, 0.46, 0.078), 0.29, 0.18, 1.35),
        filament=simple("Tungsten filament", (1.0, 0.66, 0.27), 0.06, 0.20, 4.2),
        prism=simple("Amber prism ridges", (0.76, 0.29, 0.057), 0.32, 0.17, 1.2),
        red=simple("Tail lens", (0.43, 0.026, 0.008), 0.22, 0.24, 0.65),
        screen=simple("Instrument phosphor", (0.23, 0.59, 0.51), 0.15, 0.28, 0.65),
    )
