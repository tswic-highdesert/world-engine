#!/usr/bin/env python3
"""Grow local-space vault trees and cook three indexed meshes from the same skeleton."""

import argparse
import hashlib
import json
import math
import shutil
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from cook_tree_bases import KINDS, MATERIALS, ROOT, mesh_obj, studio_materials

TAU = math.tau
UP = np.array([0.0, 1.0, 0.0])
BARK, PALE, DARK, LEAF = 30.25, 31.0, 32.16, 55.0
LEVELS = ("close", "flight", "distant")
LEAVES = ROOT / "third_party/rosette_leaves"
SCANS = ROOT / "third_party/buttress"


def unit(v):
    return v / np.maximum(1.0e-12, np.linalg.norm(v, axis=-1, keepdims=True))


def radial(angle):
    return np.stack(np.broadcast_arrays(np.cos(angle), 0.0, np.sin(angle)), axis=-1)


def col(v):
    return np.asarray(v)[..., None]


def cubic(points, t):
    a, b, c, d = points
    t = col(t)
    return (
        (1 - t) ** 3 * a + 3 * t * (1 - t) ** 2 * b + 3 * t * t * (1 - t) * c + t**3 * d
    )


def height_at(tile, u, v):
    x, y = u * 32 - 0.5, v * 32 - 0.5
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    a, b = x - i, y - j
    return (
        (1 - a) * (1 - b) * tile[j % 32, i % 32]
        + a * (1 - b) * tile[j % 32, (i + 1) % 32]
        + (1 - a) * b * tile[(j + 1) % 32, i % 32]
        + a * b * tile[(j + 1) % 32, (i + 1) % 32]
    )


class MeshBudgetError(ValueError):
    """A complete tree exceeds one of the native package limits."""


class Mesh:
    def __init__(self, tiles, collision):
        self.tiles = tiles
        self.collision = collision
        self.parts = []
        self.indices = []
        self.size = 0

    def grid(self, pos, u, v, kind, *, ring=False, relief=0.0, reverse=False, caps=()):
        rows, cols = pos.shape[:2]

        def normals(points):
            along = np.gradient(points, axis=0)
            across = np.gradient(points, axis=1)
            if ring:
                across[:, 0] = across[:, -1] = points[:, 1] - points[:, -2]
            return unit(np.cross(along, across)) * (-1 if reverse else 1)

        n = normals(pos)
        if relief:
            bark = kind == BARK
            offset = (
                height_at(
                    self.tiles[0 if bark else 1],
                    u * (1.95 if bark else 0.87),
                    v * (1.04 if bark else 1.19),
                )
                * relief
            )
            if ring:
                offset[:, -1] = offset[:, 0]
            pos = pos + n * col(offset)
            n = normals(pos)
        vertices = np.concatenate(
            [pos, n, np.stack(np.broadcast_arrays(u, v, kind), axis=-1)], axis=-1
        )
        if not np.isfinite(vertices).all():
            raise ValueError("Non-finite tree chart")
        ids = np.arange(rows * cols).reshape(rows, cols)
        a, b, c, d = ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]
        faces = np.stack([a, b, c, a, c, d], axis=-1).reshape(-1, 3)
        self.indices.append((faces[:, ::-1] if reverse else faces) + self.size)
        self.parts.append(vertices.reshape(-1, 9))
        self.size += rows * cols

        for row in caps:
            rim = vertices[row, :-1].copy()
            center = rim.mean(axis=0)
            face = np.cross(rim[1, :3] - center[:3], rim[0, :3] - center[:3])
            if row == 0:
                face = -face
            center[3:6] = unit(face)
            rim[:, 3:6] = center[3:6]
            points = np.vstack([center, rim])
            k = np.arange(len(rim))
            triangles = np.column_stack(
                [np.zeros_like(k), 1 + (k + 1) % len(rim), 1 + k]
            )
            self.parts.append(points)
            self.indices.append(
                (triangles[:, ::-1] if row == 0 else triangles) + self.size
            )
            self.size += len(points)

    def finish(self):
        vertices = np.concatenate(self.parts).astype("<f4")
        indices = np.concatenate(self.indices)
        # Wound tips and curled strips collapse to fans at their endpoints.
        # Drop their zero-area triangles and give singular normals a finite
        # area-weighted normal from the faces that actually meet there.
        points = vertices[indices, :3]
        face = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        keep = np.linalg.norm(face, axis=1) > 1.0e-9
        indices, face = indices[keep], face[keep]
        used, remap = np.unique(indices, return_inverse=True)
        vertices = vertices[used]
        indices = remap.reshape(-1, 3)
        missing = np.linalg.norm(vertices[:, 3:6], axis=1) < 0.5
        if missing.any():
            sums = np.zeros_like(vertices[:, :3])
            for corner in indices.T:
                np.add.at(sums, corner, face)
            vertices[missing, 3:6] = unit(sums[missing])
        vertices[:, 3:6] = unit(vertices[:, 3:6])
        if not np.isfinite(vertices).all() or np.any(
            abs(np.linalg.norm(vertices[:, 3:6], axis=1) - 1) > 0.005
        ):
            raise ValueError("Invalid tree basis")
        if len(vertices) > 65536:
            raise MeshBudgetError(
                f"{len(vertices)} vertices exceed the 16-bit index range"
            )
        return vertices, indices.astype("<u2")


def collision_obj(path, surfaces):
    """Write closed trunk and limb components in the visual mesh's Y-up metres."""
    offset = 1
    face_count = 0
    with path.open("w") as out:
        out.write(
            "# Vault tree static collision, Y-up metres, basal pivot at the origin.\n"
        )
        for i, rings in enumerate(surfaces):
            rows, sides, _ = rings.shape
            out.write(f"o wood_{i}\n")
            for x, y, z in rings.reshape(-1, 3):
                out.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
            ids = offset + np.arange(rows * sides).reshape(rows, sides)

            def face(a, b, c):
                out.write(f"f {a} {b} {c}\n")

            for j in range(rows - 1):
                for k in range(sides):
                    n = (k + 1) % sides
                    face(ids[j, k], ids[j + 1, k], ids[j + 1, n])
                    face(ids[j, k], ids[j + 1, n], ids[j, n])
            # Fan around ring centers so even the deeply fluted root skirt
            # has a correctly oriented, closed cap.
            for row in (0, rows - 1):
                x, y, z = rings[row].mean(axis=0)
                out.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
                center = offset + rows * sides + (row != 0)
                for k in range(sides):
                    a, b = ids[row, k], ids[row, (k + 1) % sides]
                    face(center, a, b) if row == 0 else face(center, b, a)
            offset += rows * sides + 2
            face_count += 2 * rows * sides
    return face_count


def axis_grid(rows, sides):
    return np.linspace(0, 1, rows + 1)[:, None], np.linspace(0, 1, sides + 1)[None, :]


def tube(
    mesh,
    points,
    radius,
    end,
    rows,
    sides,
    phase,
    *,
    kind=BARK,
    flat=1.0,
    flute=0.09,
    buried_start=False,
):
    """Parallel sections of a Bezier sweep. The first frame faces across the curve."""
    t, u = axis_grid(rows, sides)
    axis = cubic(points, t)
    along = unit(cubic(points, t + 0.0002) - cubic(points, t - 0.0002))
    chord = points[-1] - points[0]
    ref = radial(math.atan2(chord[2], chord[0]) + math.pi / 2)
    x = unit(ref - along * np.sum(ref * along, axis=-1, keepdims=True))
    z = unit(np.cross(x, along))
    a = u * TAU
    r = end + (radius - end) * (1 - t) ** 0.88
    if buried_start:
        join = np.minimum(t / 0.23, 1.0)
        r *= 0.035 + 0.965 * join**2 * (3 - 2 * join)
    folds = (
        1
        + flute * np.cos(5 * a + phase + 1.5 * t)
        + 0.44 * flute * np.cos(9 * a - 0.6 * t)
    )
    pos = axis + col(r * folds) * (x * col(np.cos(a) * flat) + z * col(np.sin(a)))
    if mesh.collision is not None and kind == BARK and radius >= 0.35:
        row = np.rint(np.linspace(0, rows, 5)).astype(int)
        side = np.rint(np.arange(6) * sides / 6).astype(int)
        mesh.collision.append(pos[row[:, None], side])
    length = np.linalg.norm(
        np.diff(cubic(points, np.linspace(0, 1, 24)), axis=0), axis=-1
    ).sum()
    mesh.grid(
        pos,
        u * max(1, round(TAU * radius * 0.68)) + phase,
        t * length * 0.52,
        kind,
        ring=True,
        caps=(-1,),
        relief=min(0.084, radius * 0.085) if kind == BARK else 0.018,
    )


def lamina(
    mesh,
    local,
    forward,
    lateral,
    up,
    length,
    half_width,
    pitch,
    curve,
    twist,
    phase,
    profile,
    sections,
    bend_start,
    bend_end,
):
    """A swept, keeled blade with one root and one tip shared by both flanks."""
    t = np.linspace(0, 1, max(2, sections) + 1)[:, None]
    s = np.array([[-1.0, 0.0, 1.0]])
    arch = np.sin(math.pi * t)
    ring = profile[np.rint(t[:, 0] * (len(profile) - 1)).astype(int)]
    left, rib, right, v = [x[:, None] for x in ring.T]
    # Preserve the asymmetry of each photographed margin in the geometry.
    widths = np.where(s < 0, rib - left, right - rib)
    norm = np.max(np.maximum(rib - left, right - rib))
    extent = half_width * (0.46 * arch**0.72 + 0.54 * widths / max(0.001, norm))
    extent[[0, -1]] = 0.0
    across = s * extent
    roll = 0.17 * math.sin(phase) + twist * t + 0.13 * np.sin(4 * t + phase)
    fold = extent * (0.18 * abs(s) + 0.11 * s * s * np.sin(7 * t + phase))
    center = (
        local
        + col(length * t) * forward
        + col(length * (pitch * t + 0.14 * arch - curve * t * t)) * up
    )
    center += col(length * 0.14 * arch * twist) * lateral
    pos = (
        center
        + col(across * np.cos(roll) - fold * np.sin(roll)) * lateral
        + col(across * np.sin(roll) + fold * np.cos(roll)) * up
    )
    uv = rib + s * widths
    axes = unit(np.gradient(center, axis=0))
    normals = unit(np.cross(np.gradient(pos, axis=1), np.gradient(pos, axis=0)))
    normals[0] = normals[1]
    normals[-1] = normals[-2]
    normals[:, 1] = unit(np.cross(lateral, axes[:, 0]))
    kind = LEAF + 0.25 * (bend_start + (bend_end - bend_start) * t)
    chart = np.concatenate(
        [pos, normals, np.stack(np.broadcast_arrays(uv, v, kind), axis=-1)], axis=-1
    )
    vertices = np.concatenate(
        [chart[0, 1:2], chart[1:-1].reshape(-1, 9), chart[-1, 1:2]]
    )
    if sections == 1:
        mesh.parts.append(vertices[[0, 1, 3, 4]])
        mesh.indices.append(np.array([[0, 2, 1], [1, 2, 3]]) + mesh.size)
        mesh.size += 4
        return
    last = len(vertices) - 1
    faces = [[0, 2, 1], [0, 3, 2]]
    for j in range(1, sections - 1):
        a = 1 + (j - 1) * 3
        faces.extend(
            [
                [a, a + 1, a + 4],
                [a, a + 4, a + 3],
                [a + 1, a + 2, a + 5],
                [a + 1, a + 5, a + 4],
            ]
        )
    faces.extend([[last - 3, last - 2, last], [last - 2, last - 1, last]])
    # Across points toward the right margin. Across x growth faces the sky.
    mesh.parts.append(vertices)
    mesh.indices.append(np.asarray(faces) + mesh.size)
    mesh.size += len(vertices)


def crown_spray(
    mesh,
    profiles,
    level,
    origin,
    angle,
    length,
    width,
    pitch,
    droop,
    twist,
    ph,
    specimen,
    compound,
):
    forward = radial(angle)
    side = radial(angle + math.pi / 2)
    if not compound:
        lamina(
            mesh,
            origin,
            forward,
            side,
            UP,
            length,
            width,
            pitch,
            droop,
            twist,
            ph,
            profiles[specimen],
            (11, 5, 3)[level],
            0.0,
            1.0,
        )
        return

    # The stalk bears staggered pairs. Every leaflet keeps its own scanned
    # midrib and terminal point at all three levels, including its wind weight.
    length *= 1.28

    def stalk(t):
        return (
            origin
            + col(length * t) * forward
            + col(length * (pitch * t + 0.21 * np.sin(math.pi * t) - droop * t * t))
            * UP
            + col(0.13 * length * np.sin(t * math.pi) * twist) * side
        )

    count = 5 + int(ph * 0.51)
    t, u = axis_grid((count + 1, 5, 3)[level], 2)
    s = 2 * u - 1
    stalk_width = width * (0.055 * (1 - t) + 0.014)
    pos = (
        stalk(t)
        + col(s * stalk_width) * side
        + col((1 - abs(s)) * stalk_width * 0.56) * UP
    )
    outline = profiles[specimen]
    row = outline[np.rint(t[:, 0] * (len(outline) - 1)).astype(int)]
    mesh.grid(pos, row[:, 1:2] + 0.0016 * s, row[:, 3:4], LEAF + 0.25 * t, reverse=True)
    for j in range(count):
        for flank in (-1, 1):
            f = 0.075 + 0.83 * (j + 0.20 * (flank + 1)) / count
            reach = (
                width * (0.87 + 1.1 * math.sin(f * math.pi) ** 0.70) * (1 - 0.42 * f)
            )
            direction = unit(forward * (0.55 + 0.59 * f) + side * flank)
            across = np.cross(direction, UP)
            tilt = 0.27 * math.cos(ph + f * 3) * flank
            lamina(
                mesh,
                stalk(f),
                direction,
                across,
                UP,
                reach,
                reach * (0.11 + 0.06 * f),
                pitch * (1 - f) * 0.35 + tilt,
                0.19 + 0.19 * f,
                twist * 0.5 + flank * 0.24,
                ph + j * 0.68,
                profiles[(specimen + j // 3) % 5],
                (4, 2, 1)[level],
                f,
                min(1.0, f + 0.12),
            )
    lamina(
        mesh,
        stalk(0.90),
        forward,
        side,
        UP,
        width * 1.25,
        width * 0.18,
        -0.25,
        0.32,
        twist,
        ph,
        profiles[specimen],
        (4, 2, 1)[level],
        0.90,
        1.0,
    )


def grow(seed, level, tiles, profiles, collision=None, compound_limit=100):
    rng = np.random.default_rng(seed)
    rand = rng.uniform
    mesh = Mesh(tiles, collision)
    h = rand(23.5, 31.0)
    radius = h * rand(0.064, 0.081)
    phase = rand(0, TAU)
    wind = radial(rand(0, TAU))
    exposure = np.random.default_rng(seed ^ 0xC06).random(2)[1]
    lean = radial(rand(0, TAU)) * rand(0.07, 0.14) * h
    feet = int(rng.integers(6, 9))
    root_angles = np.arange(feet) * TAU / feet + phase + rand(-0.18, 0.18, feet)
    root_reach = rand(1.9, 3.55, feet) * radius
    root_wave = rand(-0.48, 0.48, feet)
    wound = phase + 0.44

    def axis(t):
        return (
            col(t * h - 0.36) * UP
            + col(t * t) * (lean + wind * h * (exposure**2 * 0.26))
            + col(np.sin(t * math.pi * 1.4) * t) * wind * (0.065 * h)
        )

    def skin(t, a):
        base = radius * (0.036 + (1 - t) ** 0.74)
        foot = np.zeros(np.broadcast_shapes(t.shape, a.shape))
        for angle, reach, wave in zip(root_angles, root_reach, root_wave):
            angle = angle + wave * np.sin(4.8 * t) + 0.16 * t
            width = 0.13 + 0.10 * (1 - np.exp(-6 * t))
            fin = np.exp((np.cos(a - angle) - 1) / width**2)
            foot += reach * (np.exp(-t * 13) + 0.13 * np.exp(-t * 3)) * fin
        grain = a + 0.06 * np.sin(9 * t + 0.8 * np.cos(3 * a)) + 0.13 * t
        cords = (
            0.066 * np.cos(13 * grain + phase)
            + 0.039 * np.sin(27 * grain)
            + 0.019 * np.cos(43 * grain - 9 * t)
        )
        return axis(t) + col(base * (1 + cords) + foot) * radial(a)

    # The mouth is a literal gap in the circumferential loft. Both returns and
    # the recessed back chart share their boundary rows with the outer bark.
    low, high = 0.065, 0.342

    def mouth(t):
        q = np.clip((t - low) / (high - low), 0, 1)
        opening = np.sin(q * math.pi) ** 0.78
        center = wound + 0.34 * np.sin(5 * t) + 0.17 * q
        return center, opening * (0.32 + 0.04 * np.sin(q * 11)), opening

    if collision is not None:
        t = np.array([0, 0.035, low, 0.14, 0.23, high, 0.53, 0.75, 1.0])[:, None]
        a = wound + np.arange(32)[None, :] * TAU / 32
        c, w, o = mouth(t)
        inner = np.exp((np.cos(a - c) - 1) / np.maximum(0.001, w * 0.64) ** 2)
        collision.append(skin(t, a) - col(0.64 * radius * o * inner) * radial(c))

    sides = (100, 52, 28)[level]
    for start, stop, rows in [
        (0, low, (10, 5, 3)),
        (low, high, (30, 16, 8)),
        (high, 1, (40, 20, 12)),
    ]:
        t, u = axis_grid(rows[level], sides)
        t = start + (stop - start) * t
        c, w, o = mouth(t)
        a = c + w + (TAU - 2 * w) * u
        pos = skin(t, a)
        # Use a continuous, periodic grain chart. Pin scan relief to zero on
        # section rims and wound edges where two different materials meet.
        n = radial(a)
        uvx = (a - wound) * round(TAU * radius * 0.70) / TAU
        uvy = t * h * 0.52
        fade = np.minimum(1, np.minimum(u, 1 - u) * 40) * np.minimum(
            1, np.minimum(t - start, stop - t) * 220
        )
        pos += n * col(height_at(tiles[0], uvx * 1.95, uvy * 1.04) * 0.085 * fade)
        mesh.grid(
            pos,
            uvx,
            uvy,
            BARK,
            ring=start != low,
            caps=(0,) if start == 0 else (-1,) if stop == 1 else (),
        )
        if start == low:
            for side in (-1, 1):
                t, s = axis_grid(rows[level], (5, 3, 1)[level])
                t = low + (high - low) * t
                c, w, o = mouth(t)
                edge = skin(t, c + side * w)
                back = skin(t, c + side * w * 0.68) - col(0.65 * radius * o) * radial(c)
                mesh.grid(
                    edge + col(s) * (back - edge),
                    s * 0.42,
                    t * h * 0.68,
                    DARK if side < 0 else PALE,
                    reverse=side > 0,
                )
            t, u = axis_grid(rows[level], (10, 6, 3)[level])
            t = low + (high - low) * t
            c, w, o = mouth(t)
            a = c + w * 0.68 * (2 * u - 1)
            pos = skin(t, a) - col(
                radius * o * (0.65 + 0.12 * np.sin(math.pi * u))
            ) * radial(c)
            wood_v = t * h * 0.68
            pos += radial(c) * col(
                np.sin(math.pi * u)
                * o
                * height_at(tiles[1], u * 0.81 * 0.87, wood_v * 1.19)
                * 0.023
            )
            mesh.grid(pos, u * 0.81, wood_v, DARK)
    # Cambium strips curl out on both sides of the split. Upper ends grow
    # back into the bole; lower edges show pale wood in profile.
    bark_rng = np.random.default_rng(seed ^ 0xBAC)
    for i in range(18):
        side = (-1, 1)[i % 2]
        draw = rand if i < 10 else bark_rng.uniform
        start = (
            draw(0.08, 0.14)
            if i < 2
            else draw(0.026, 0.28)
            if i < 10
            else draw(0.14, 0.63)
        )
        end = start + draw(0.09, 0.24)
        offset = 0.0 if i < 2 else draw(0.30, 2.5) * side if i < 10 else i * 2.39996
        width, lift = draw(0.09, 0.21), draw(0.10, 0.24) * radius
        t, s = axis_grid(
            ((22, 11, 5) if i < 10 else (12, 6, 3))[level],
            ((5, 3, 2) if i < 10 else (3, 2, 1))[level],
        )
        y = start + t * (end - start)
        if level == 2 and i >= 4:
            continue
        c, w, o = mouth(y)
        hinge = c + side * (w + 0.10) + offset
        swell = np.sin(math.pi * t) ** 0.75
        notch = 1.0 + 0.16 * np.sin(24 * t + i) + 0.105 * np.sin(47 * t + phase)
        curl = np.maximum(0.0, s - 0.57) ** 2
        a = hinge + side * (
            0.064 * np.sin(6 * t + i) * swell
            + width * swell * (0.22 - s + 1.35 * curl) * notch
        )
        raised = swell * lift * (s**1.7 + 0.44 * curl) - 0.042
        outer = skin(y, a) + col(raised) * radial(a)
        relief = (
            height_at(tiles[0], a * radius * 0.70 * 1.95, y * h * 0.52 * 1.04) * 0.085
        )
        outer += col(swell * relief) * radial(a)
        inner = outer - col(0.032 * swell * s) * radial(a)
        mesh.grid(outer, a * radius * 0.70, y * h * 0.52, BARK, reverse=side > 0)
        mesh.grid(inner, a * radius * 0.70, y * h * 0.52, PALE, reverse=side < 0)
        edge = np.concatenate([outer[:, -1:], inner[:, -1:]], axis=1)
        mesh.grid(edge, np.array([[0.0, 0.024]]), y * h * 0.52, PALE, reverse=side > 0)

    # Detached spans between the descending prop and the fluted trunk admit
    # daylight. Some props bifurcate before entering the soil.
    for i, (angle, reach) in enumerate(zip(root_angles, root_reach)):
        d = radial(angle)
        side = radial(angle + math.pi / 2)
        start = rand(0.14, 0.31)
        # The prop grows from solid wood on the shoulder of the wound.
        # A tube starting straight across the split exposes its cut end.
        mouth_angle, _, _ = mouth(start)
        offset = math.remainder(angle - mouth_angle, TAU)
        turn = math.copysign(max(0.0, 1.28 - abs(offset)), offset)
        shoulder = radial(angle + turn)
        inset = min(1.0, abs(turn) * 2.0)
        origin = axis(start) + shoulder * (0.38 - 0.61 * inset) * radius
        toe = (
            d * (radius + reach) * rand(1.0, 1.36)
            + side * rand(-0.45, 0.45) * radius
            - UP * 0.55
        )
        p = [
            origin,
            origin + shoulder * radius * rand(0.42, 1.2) - UP * h * 0.19,
            toe
            - d * 1.8 * radius
            + side * math.sin(angle) * radius * 0.74
            + UP * rand(0.35, 1.9),
            toe,
        ]
        tube(
            mesh,
            p,
            radius * rand(0.46, 0.72),
            0.22,
            (24, 13, 7)[level],
            (16, 10, 6)[level],
            angle,
            flat=0.57,
            buried_start=True,
        )
        # Old props grow a descending flange. At the foot it divides around
        # an opening, then narrows to a long buried rootlet.
        t, u = axis_grid((19, 11, 6)[level], (12, 8, 5)[level])
        spine = cubic(p, t)
        bulge = np.sin(math.pi * t) ** 0.72
        depth = radius * (0.09 + bulge * (0.46 + 0.22 * math.cos(angle)))
        spread = radius * (0.08 + 0.27 * bulge)
        sweep = 0.5 - 0.5 * np.cos(u * TAU)
        profile = (
            spine
            - col(depth * sweep) * UP
            - col((0.4 + 1.3 * t) * depth * sweep) * d
            + col(spread * np.sin(TAU * u)) * side
        )
        mesh.grid(
            profile,
            u * 2 + angle,
            t * np.linalg.norm(toe - origin) * 0.55,
            BARK,
            ring=True,
            relief=0.052,
            reverse=True,
        )
        if i % 2 == 0:
            p0 = cubic(p, 0.42)
            foot = toe + side * radius * rand(1.0, 1.9)
            tube(
                mesh,
                [p0, p0 + side * 0.85 * radius, foot + UP * 1.8, foot],
                radius * 0.27,
                0.12,
                (14, 8, 5)[level],
                (10, 7, 4)[level],
                angle + 0.5,
                flat=0.74,
                buried_start=True,
            )

    sprays = []
    young_flushes = []
    flush_rng = np.random.default_rng(seed ^ 0xF175)

    def fan(start, heading, size, tilt):
        count = int(rng.integers(5, 8))
        for j in range(count):
            age = (j + 0.5) / count
            a = heading + j * 2.39996 + rand(-0.43, 0.43)
            length = size * rand(0.76, 1.24) * (0.62 + 0.55 * age)
            width = length * rand(0.13, 0.22)
            sprays.append(
                (
                    start,
                    a,
                    length,
                    width,
                    tilt + (0.38 - 0.48 * age),
                    rand(0.16, 0.58) + age * 0.20,
                    rand(-0.52, 0.52),
                    rand(0, TAU),
                    min(4, int(age * 4.6)),
                    j == count - 1 or j == count - 3,
                )
            )

    # A sheltered individual can carry a competing leader. More exposed
    # crowns grow downwind, with shorter branches on the weather side.
    fork_start = axis(0.37)
    fork_dir = radial(phase + 0.8)
    fork_reach = h * (0.12 + 0.19 * (1 - exposure))
    fork_tip = axis(0.90) + fork_dir * fork_reach
    fork = [
        fork_start,
        fork_start + fork_dir * radius * 0.76 + UP * h * 0.18,
        fork_tip - fork_dir * fork_reach * 0.67 - UP * h * 0.18,
        fork_tip,
    ]
    tube(
        mesh,
        fork,
        radius * (0.52 + 0.20 * (1 - exposure)),
        0.065,
        (27, 15, 9)[level],
        (16, 10, 6)[level],
        phase + 0.8,
    )
    fan(fork_tip, phase + 0.8, h * 0.135, 0.47)
    count = int(rng.integers(12, 16))
    for i in range(count):
        q = i / (count - 1)
        y = 0.40 + 0.56 * q + rand(-0.018, 0.018)
        a = phase + i * 2.39996 + rand(-0.45, 0.45)
        d = radial(a)
        side = radial(a + math.pi / 2)
        span = h * rand(0.31, 0.47) * (0.90 + 0.24 * math.sin(q * math.pi) - 0.30 * q)
        lift = h * rand(0.10, 0.20) * (1 - 0.45 * q)
        span *= 0.73 + 0.39 * exposure + 0.40 * exposure * np.dot(d, wind)
        p0 = cubic(fork, 0.23 + 0.72 * q) if i % 3 == 1 else axis(y)
        elbow = (
            p0
            + d * 0.16 * span
            + UP * 0.76 * lift
            + side * span * 0.16 * math.sin(phase + i)
        )
        tip = p0 + d * span + UP * lift + wind * span * 0.23
        p = [
            p0,
            elbow,
            p0
            + d * span * 0.71
            + UP * lift * 0.37
            - side * span * 0.14 * math.sin(phase + i),
            tip,
        ]
        r = radius * rand(0.36, 0.56) * (1 - 0.48 * q)
        tube(mesh, p, r, 0.045, (16, 10, 6)[level], (12, 8, 5)[level], a)
        fan(tip, a, span * rand(0.32, 0.49), 0.15)
        # Stagger lateral forks and daughter fans, allowing sky between tiers.
        for j in range(int(rng.integers(2, 5))):
            f = 0.32 + 0.15 * j + rand(-0.04, 0.06)
            attach = cubic(p, f)
            sign = (-1, 1)[j % 2]
            direction = unit(d * rand(0.30, 0.90) + side * sign)
            reach = span * rand(0.29, 0.56)
            end = attach + direction * reach + UP * lift * rand(0.25, 0.61)
            twig = [
                attach,
                attach + direction * 0.18 * reach + UP * 0.26 * lift,
                end - direction * 0.44 * reach - UP * 0.18 * lift,
                end,
            ]
            # Lateral flushes arise at successive nodes below a terminal fan.
            # They give large sun leaves a smaller, overlapping layer beneath.
            for node in (0.48, 0.74):
                azimuth = (
                    math.atan2(direction[2], direction[0]) + sign * (node - 0.6) * 6
                )
                for k in range(int(flush_rng.integers(3, 5))):
                    bearing = (
                        azimuth + (k - 1.5) * 0.84 + flush_rng.uniform(-0.23, 0.23)
                    )
                    size = span * flush_rng.uniform(0.15, 0.29)
                    young_flushes.append(
                        (
                            cubic(twig, node + k * 0.013),
                            bearing,
                            size,
                            flush_rng.uniform(0.16, 0.24),
                            flush_rng.uniform(0.13, 0.55),
                            flush_rng.uniform(0.26, 0.68),
                            flush_rng.uniform(-0.58, 0.58),
                            flush_rng.uniform(0, TAU),
                            int(flush_rng.integers(0, 5)),
                        )
                    )
            tube(
                mesh,
                twig,
                r * (1 - f) * 0.77,
                0.035,
                (10, 6, 4)[level],
                (8, 6, 4)[level],
                a + j,
            )
            fan(end, a + sign * 0.7, span * rand(0.26, 0.43), rand(-0.05, 0.36))
        # Fertile cords terminate in fluted, three-valved seed pods.
        if i % 3 == 1:
            for j in range(3):
                p0 = cubic(p, 0.53 + j * 0.09)
                length = rand(0.065, 0.17) * h
                bottom = p0 - UP * length + wind * 0.24
                tube(
                    mesh,
                    [
                        p0,
                        p0 - UP * length * 0.38 + side * 0.18,
                        bottom + UP * 0.38,
                        bottom,
                    ],
                    0.055,
                    0.018,
                    (12, 7, 4)[level],
                    (6, 5, 3)[level],
                    a,
                    kind=DARK,
                )
                t, u = axis_grid((12, 7, 3)[level], (15, 9, 4)[level])
                swell = np.sin(math.pi * t) ** 0.71
                radius_pod = 0.012 + (0.18 + 0.08 * math.sin(a + j)) * swell * (
                    1.42 - 0.68 * t
                )
                lobed = radius_pod * (1 + 0.26 * np.cos(3 * TAU * u + 1.2 * t))
                fruit = (
                    bottom
                    + col(0.90 * t - 0.76) * UP
                    + col(lobed) * radial(u * TAU)
                    + col(0.11 * (1 - t) ** 2) * side
                )
                mesh.grid(fruit, 3 * u, t, 22.0, ring=True, caps=(0, -1))
                for k in range(3 if level < 2 else 0):
                    v, s = axis_grid((8, 5, 3)[level], 2)
                    angle = (
                        a
                        + k * TAU / 3
                        + (s - 0.5) * 1.55 * np.sin(v * math.pi) ** 0.64
                        + 0.55 * v
                    )
                    radius_bract = (0.016 + 0.26 * np.sin(v * math.pi) ** 0.65) * (
                        1 + 0.29 * v
                    )
                    bract = (
                        bottom
                        + col(0.06 - v * 0.60) * UP
                        + col(radius_bract) * radial(angle)
                    )
                    mesh.grid(bract, 4 + s, v, 23.0, reverse=True)

    fan(axis(1.0), phase, h * 0.12, 0.64)
    # Keep uint16 indexing for a very fertile crown. Thin the most crowded
    # compound flushes in growth order; all LODs make the same selection.
    mature = [i for i, spray in enumerate(sprays) if spray[-1]]
    retained = {
        mature[i]
        for i in np.linspace(
            0, len(mature) - 1, min(compound_limit, len(mature)), dtype=int
        )
    }
    for i, spray in enumerate(sprays):
        crown_spray(mesh, profiles, level, *spray[:-1], i in retained)
    for (
        base,
        heading,
        length,
        width,
        pitch,
        droop,
        twist,
        phase,
        specimen,
    ) in young_flushes:
        lamina(
            mesh,
            base,
            radial(heading),
            radial(heading + math.pi / 2),
            UP,
            length,
            width * length,
            pitch,
            droop,
            twist,
            phase,
            profiles[specimen],
            (4, 3, 2)[level],
            0.0,
            1.0,
        )
    return mesh.finish()


def grow_levels(seed, tiles, profiles, limits):
    # A prolific seed can outgrow one index buffer. Replace some compound
    # fans with entire blades, making the same choice at every distance.
    for compound_limit in range(100, -1, -20):
        collision, levels = [], []
        try:
            for i, limit in enumerate(limits):
                vertices, indices = grow(
                    seed,
                    i,
                    tiles,
                    profiles,
                    collision if i == 0 else None,
                    compound_limit,
                )
                if len(indices) > limit:
                    raise MeshBudgetError(
                        f"{LEVELS[i]} has {len(indices)} triangles (limit {limit})"
                    )
                levels.append((vertices, indices))
        except MeshBudgetError as error:
            if compound_limit == 0:
                raise MeshBudgetError(f"Seed {seed}: {error}") from error
            continue
        return levels, collision


def cook(args):
    config = json.loads(args.recipe.read_text())
    refs = config["materials"]
    tiles = [
        np.fromfile(SCANS / ref, dtype=np.uint8).reshape(32, 32) / 255.0 - 0.5
        for ref in ("willow.r8", "wood.r8")
    ]
    profiles = [np.array(p) for p in json.loads((LEAVES / "outlines.json").read_text())]
    seeds = args.seed or config["seeds"]
    if len(config["triangle_limits"]) != 3 or min(config["triangle_limits"]) < 1:
        raise ValueError("Supply a positive triangle limit for each of the three LODs")
    if any(not 0 <= seed <= 2147483647 for seed in seeds):
        raise ValueError("Choose a tree seed between 0 and 2147483647")
    args.output.mkdir(parents=True, exist_ok=True)
    report = {}
    if args.studio:
        args.studio.mkdir(parents=True, exist_ok=True)
        studio_materials(args.studio, refs)
        from PIL import Image, ImageOps

        with Image.open(LEAVES / "Color.jpg") as source:
            value = source.convert("L", (0.25, 0.60, 0.15, 0))
            lamina = ImageOps.colorize(value, (19, 29, 21), (105, 111, 65))
            scan = source.point(lambda v: v * 0.46)
            Image.blend(lamina, scan, 0.19).save(args.studio / "crown.jpg", quality=95)
        for src in ("Roughness", "NormalGL"):
            shutil.copyfile(LEAVES / (src + ".jpg"), args.studio / (src + ".jpg"))
        with (args.studio / "trees.mtl").open("a") as f:
            f.write(
                "newmtl crown\nKd 1 1 1\nmap_Kd crown.jpg\nnorm NormalGL.jpg\nmap_Pr Roughness.jpg\n\nnewmtl bract\nKd .24 .21 .11\nPr .6\n\nnewmtl capsule\nKd .52 .34 .14\nPr .54\n"
            )
    with TemporaryDirectory(dir=args.output) as tmp:
        dest = Path(tmp)
        for seed in seeds:
            name = f"vault-tree-{seed}"
            path = dest / (name + ".bin")
            levels, collision = grow_levels(
                seed, tiles, profiles, config["triangle_limits"]
            )
            proxy = dest / f"{name}-collision.obj"
            proxy_faces = collision_obj(proxy, collision)
            bounds = [
                float(v)
                for op in (np.min, np.max)
                for v in op([op(m[:, :3], axis=0) for m, _ in levels], axis=0)
            ]
            stats = {}
            with path.open("wb") as f:
                f.write(b"RVBASE01" + struct.pack("<I", 1))
                for role in MATERIALS:
                    f.write(struct.pack("64s", refs[role].encode()))
                f.write(struct.pack("<ii6f", 0, 0, *bounds))
                for i, (vertices, indices) in enumerate(levels):
                    tris = indices.size // 3
                    stats[LEVELS[i]] = {
                        "triangles": tris,
                        "vertices": len(vertices),
                        "bytes": vertices.nbytes + indices.nbytes,
                    }
                    f.write(struct.pack("<II", len(vertices), indices.size))
                    f.write(vertices.tobytes())
                    f.write(indices.tobytes())
                    if args.studio:
                        mesh_obj(
                            args.studio / f"{name}-{LEVELS[i]}.obj",
                            vertices.tobytes(),
                            indices.flatten().tolist(),
                            {**KINDS, 22: "capsule", 23: "bract", 55: "crown"},
                        )
            report[str(seed)] = {
                "bounds_m": bounds,
                "collision": {
                    "file": proxy.name,
                    "triangles": proxy_faces,
                    "closed_parts": len(collision),
                },
                "lods": stats,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        input_files = [
            args.recipe,
            Path(__file__),
            LEAVES / "outlines.json",
            LEAVES / "rosette.ktx",
            *(
                ROOT / "third_party/root_vault_bank" / refs[k]
                for k in ("moss", "moss_normal")
            ),
            *(SCANS / k for k in ("willow.r8", "wood.r8", refs["bark"], refs["wood"])),
        ]
        manifest = {
            "inputs": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in input_files
            },
            "numpy_version": np.__version__,
            "trees": report,
        }
        (dest / "vault-trees.json").write_text(json.dumps(manifest, indent=2) + "\n")
        for path in dest.iterdir():
            path.replace(args.output / path.name)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--seed",
        action="append",
        type=int,
        help="Repeat for more trees. Defaults to the species recipe.",
    )
    p.add_argument("--recipe", type=Path, default=ROOT / "workshop/vault-trees.json")
    p.add_argument("--output", type=Path, default=ROOT / "assets/trees")
    p.add_argument("--studio", type=Path)
    cook(p.parse_args())
