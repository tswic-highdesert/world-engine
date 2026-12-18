"""Mesh primitives for meter-scale castings, stampings and tubular assemblies."""

from math import sin, cos, pi
import bpy
from mathutils import Vector

PARENT = None


def obj(name, data=None, parent=None):
    ob = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(ob)
    ob.parent = parent if parent is not None else PARENT
    if not data:
        ob.empty_display_size = 0.04
    return ob


def mesh(name, verts, faces, mat, bevel=0, smooth=False, parent=None):
    data = bpy.data.meshes.new(name)
    data.from_pydata(verts, [], faces)
    data.update()
    ob = obj(name, data, parent)
    data.materials.append(mat)
    # Physical-size, box-projected UVs. Shared scale keeps powder coat grain
    # consistent from a wheel casting down to a small latch.
    uv = data.uv_layers.new(name="Workshop UV")
    for poly in data.polygons:
        n = poly.normal
        axis = max(range(3), key=lambda a: abs(n[a]))
        axes = [(1, 2), (0, 2), (0, 1)][axis]
        for loop in poly.loop_indices:
            co = data.vertices[data.loops[loop].vertex_index].co
            uv.data[loop].uv = tuple(co[a] / 0.24 for a in axes)
        poly.use_smooth = smooth
    if bevel:
        mod = ob.modifiers.new("Machined edge radii", "BEVEL")
        mod.width = bevel
        mod.segments = 2 if bevel >= 0.003 else 1
        mod.limit_method = "ANGLE"
        mod.harden_normals = True
        mod = ob.modifiers.new("Casting normals", "WEIGHTED_NORMAL")
        mod.keep_sharp = True
    return ob


def box(name, loc, dims, mat, bevel=0.004, parent=None):
    a, b, c = [v / 2 for v in dims]
    verts = [(x, y, z) for z in (-c, c) for y in (-b, b) for x in (-a, a)]
    faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    ob = mesh(name, verts, faces, mat, bevel, parent=parent)
    ob.location = loc
    return ob


def loft(name, rings, mat, bevel=0, smooth=False, parent=None):
    n = len(rings[0])
    faces = [tuple(reversed(range(n)))]
    for j in range(len(rings) - 1):
        for i in range(n):
            a = j * n + i
            b = j * n + (i + 1) % n
            faces.append((a, b, b + n, a + n))
    faces.append(tuple(range((len(rings) - 1) * n, len(rings) * n)))
    return mesh(name, [p for r in rings for p in r], faces, mat, bevel, smooth, parent)


def side(name, outline, y0, y1, mat, bevel=0.008, parent=None):
    # Counterclockwise XZ polygon has its normal toward port (-Y).
    area = sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(outline, outline[1:] + outline[:1]))
    if area < 0:
        outline = list(reversed(outline))
    return loft(
        name, [[(x, y, z) for x, z in outline] for y in (max(y0, y1), min(y0, y1))], mat, bevel, parent=parent
    )


def turned(name, profile, start, direction, mat, segments=48, smooth=True, bevel=0, parent=None):
    # Profile lists (distance from base, radius). Rings can step in/out
    # to model seal grooves, rim flanges and shoulders without intersections.
    rings = [
        [(r * cos(i * 2 * pi / segments), r * sin(i * 2 * pi / segments), d) for i in range(segments)]
        for d, r in profile
    ]
    ob = loft(name, rings, mat, bevel, smooth, parent)
    ob.location = start
    ob.rotation_euler = Vector(direction).to_track_quat("Z", "Y").to_euler()
    # Cylindrical UV around turned stock; close the seam outside the last face.
    uv = ob.data.uv_layers.active.data
    for j in range(len(profile) - 1):
        for i in range(segments):
            poly = ob.data.polygons[1 + j * segments + i]
            if abs(poly.normal.z) > 0.65:
                continue
            for loop, ii, jj in zip(poly.loop_indices, (i, i + 1, i + 1, i), (j, j, j + 1, j + 1)):
                uv[loop].uv = (
                    ii / segments * round(max(0.24, 2 * pi * max(r for _, r in profile)) / 0.24),
                    profile[jj][0] / 0.24,
                )
    return ob


def rod(name, a, b, r, mat, n=20, bevel=0.001, parent=None):
    v = Vector(b) - Vector(a)
    return turned(name, [(0, r), (v.length, r)], a, v, mat, n, n > 12, bevel, parent)


def tube(name, pts, r, mat, parent=None, curved=True):
    cr = bpy.data.curves.new(name, "CURVE")
    cr.dimensions = "3D"
    cr.resolution_u = 6
    cr.bevel_resolution = 3 if r >= 0.015 else 1
    cr.bevel_depth = r
    cr.use_fill_caps = True
    if curved:
        sp = cr.splines.new("BEZIER")
        sp.bezier_points.add(len(pts) - 1)
        for p, v in zip(sp.bezier_points, pts):
            p.co = v
            p.handle_left_type = p.handle_right_type = "AUTO"
    else:
        sp = cr.splines.new("POLY")
        sp.points.add(len(pts) - 1)
        for p, v in zip(sp.points, pts):
            p.co = (*v, 1)
    ob = obj(name, cr, parent)
    cr.materials.append(mat)
    return ob


def bolt(name, p, axis, radius, metal, dark, parent=None):
    v = Vector(axis).normalized()
    # Recessed internal hex socket with annular face and bevel.
    profile = [(0, radius * 0.9), (0.0015, radius), (0.0036, radius), (0.0048, radius * 0.83)]
    ob = turned(name, profile, p, v, metal, 12, True, 0, parent)
    turned(
        name + " | socket",
        [(0, radius * 0.46), (0.00035, radius * 0.43)],
        Vector(p) + v * 0.0048,
        v,
        dark,
        6,
        False,
        0,
        parent,
    )
    return ob


def drive(ob, path, index, root, prop, expression):
    driver = ob.driver_add(path, index).driver
    var = driver.variables.new()
    var.name = "amount"
    var.targets[0].id = root
    var.targets[0].data_path = '["' + prop + '"]'
    driver.expression = expression
