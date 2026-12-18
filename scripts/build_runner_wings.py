"""Build anatomically integrated, ear-palette-matched sculpted 3D Cliff Runner bat-wings
and 2048x2048 PBR maps matching the approved cliff-runner-design-sheet-v2.png and the
measured Tripo wingless body colors.

Outputs:
  assets/creatures/cliff-runner/wing-albedo.png    (2048x2048 sRGB PBR albedo)
  assets/creatures/cliff-runner/wing-normal.png    (2048x2048 Tangent-Space NormalGL)
  assets/creatures/cliff-runner/wing-orm.png       (2048x2048 AO / Roughness / Opacity to light)
  assets/creatures/cliff-runner/runner-wings.bin   (CRW1 binary mesh for flight_mesh.hpp)
  assets/creatures/cliff-runner/runner-wings.blend (Blender open-wing pair for Model Room)

Run via:
  blender -b --factory-startup --python-exit-code 1 -P scripts/build_runner_wings.py
"""
from pathlib import Path
import math
import struct
import bpy
import mathutils
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CR_DIR = ROOT / "assets/creatures/cliff-runner"
CR_DIR.mkdir(parents=True, exist_ok=True)

TEX_SIZE = 2048

# Open-wing fan geometry (right wing, engine space +X right, +Y up, -Z fwd),
# the same points as wingWrist and wingRim in runtime/flight_shader.hpp. The
# shoulder sits inside the wingless Tripo scapula and the trailing root on the
# flank at the hip, so the wing and its plagiopatagium grow out of the body.
WING_WRIST = mathutils.Vector((0.355, 0.170, -0.126))
WING_RIM = [
    mathutils.Vector((0.034,  0.126, -0.070)),  # 0: scapula
    mathutils.Vector((0.042,  0.061,  0.128)),  # 1: flank
    mathutils.Vector((0.292,  0.056,  0.302)),  # 2..5: digits V through II
    mathutils.Vector((0.565,  0.032,  0.305)),
    mathutils.Vector((0.794,  0.007,  0.282)),
    mathutils.Vector((1.008, -0.035,  0.174)),
    mathutils.Vector((0.767,  0.055, -0.006)),  # 6..7: leading edge
    mathutils.Vector((0.552,  0.123, -0.091)),
]
WING_REACH = WING_RIM[5] - WING_WRIST
HAND_NORMAL = mathutils.Vector((0.2079, 0.9435, 0.2581)).normalized()
# Signed angles in the hand plane, measured from digit II.
WING_FAN = [math.atan2(HAND_NORMAL.dot((r - WING_WRIST).cross(WING_REACH)),
                       (r - WING_WRIST).dot(WING_REACH)
                       - (r - WING_WRIST).dot(HAND_NORMAL) * WING_REACH.dot(HAND_NORMAL))
            for r in WING_RIM]
WING_SCALLOP = 0.142
WING_CAMBER = (0.018, 0.012)
BONE_GIRTH = 1.18
PANELS = 7
SEAM = 0.002
UV_LEFT = 0.075
UV_WIDTH = 0.905


def wing_surface_point(panel, u, v, hand=1.0):
    r0, r1 = WING_RIM[panel], WING_RIM[panel + 1]
    rim = r0.lerp(r1, u)
    if 1 <= panel <= 4:
        # Draw the hem toward the wrist along its ray. Even deep notches
        # stay within their own fan sector at the swept outer tip.
        radial = mathutils.Vector((rim.x - WING_WRIST.x, 0, rim.z - WING_WRIST.z))
        rim -= radial.normalized() * (WING_SCALLOP * math.sin(math.pi * u))
    p = WING_WRIST.lerp(rim, v)
    bay = 1.0 if panel <= 4 else 0.25
    p.y += WING_CAMBER[0] * math.sin(math.pi * v) + WING_CAMBER[1] * math.sin(math.pi * u) * v * bay
    if panel == 0:
        elbow = (1.0 - abs(2.0 * v - 1.0)) * (1.0 - u) ** 2
        p.y -= 0.012 * elbow
        p.z += 0.037 * elbow
    return mathutils.Vector((p.x * hand, p.y, p.z))


def wing_frame(panel, u, v, hand=1.0):
    du, dv = 0.002, 0.002
    u0, u1 = max(0.0, u - du), min(1.0, u + du)
    v0, v1 = max(0.0, v - dv), min(1.0, v + dv)
    p = wing_surface_point(panel, u, v, hand)
    tu = wing_surface_point(panel, u1, max(v, 0.025), hand) - wing_surface_point(panel, u0, max(v, 0.025), hand)
    tv = wing_surface_point(panel, u, v1, hand) - wing_surface_point(panel, u, v0, hand)
    tu = tu.normalized() if tu.length > 1e-6 else mathutils.Vector((0.0, 0.0, 1.0))
    tv = tv.normalized() if tv.length > 1e-6 else mathutils.Vector((hand, 0.0, 0.0))
    n = tu.cross(tv)
    n = n.normalized() if n.length > 1e-6 else mathutils.Vector((0.0, 1.0, 0.0))
    if n.y < 0:
        n = -n
    tu = tv.cross(n).normalized()
    return p, tu, tv, n


def map_wing_uv(panel, u, v):
    su = UV_LEFT + UV_WIDTH * ((panel + u) / float(PANELS))
    sv = 0.02 + 0.96 * v
    return su, sv


def value_noise_2d(h, w, grid, seed):
    rng = np.random.default_rng(seed)
    g = rng.random((grid + 1, grid + 1), dtype=np.float32)
    y = np.linspace(0, grid - 1e-4, h, dtype=np.float32)
    x = np.linspace(0, grid - 1e-4, w, dtype=np.float32)
    yi, xi = y.astype(np.int32), x.astype(np.int32)
    yf, xf = y - yi, x - xi
    yf = yf * yf * (3.0 - 2.0 * yf)
    xf = xf * xf * (3.0 - 2.0 * xf)
    v00 = g[yi[:, None], xi[None, :]]
    v10 = g[yi[:, None], xi[None, :] + 1]
    v01 = g[yi[:, None] + 1, xi[None, :]]
    v11 = g[yi[:, None] + 1, xi[None, :] + 1]
    top = v00 * (1.0 - xf[None, :]) + v10 * xf[None, :]
    bot = v01 * (1.0 - xf[None, :]) + v11 * xf[None, :]
    return top * (1.0 - yf[:, None]) + bot * yf[:, None]


def fbm_2d(h, w, octaves, seed):
    out = np.zeros((h, w), dtype=np.float32)
    amp, tot = 0.5, 0.0
    for i, grid in enumerate(octaves):
        out += amp * value_noise_2d(h, w, grid, seed + i * 97)
        tot += amp
        amp *= 0.5
    return out / max(tot, 1e-5)


def paint_branching_veins(size):
    """Delicate organic peach-ear-style venation radiating cleanly across the wing panels."""
    vein = np.zeros((size, size), dtype=np.float32)
    rng = np.random.default_rng(4207)

    def draw_polyline(pts, width_start, width_end, strength):
        for i in range(len(pts) - 1):
            t0 = i / max(1, len(pts) - 1)
            t1 = (i + 1) / max(1, len(pts) - 1)
            x0, y0 = pts[i][0] * (size - 1), pts[i][1] * (size - 1)
            x1, y1 = pts[i + 1][0] * (size - 1), pts[i + 1][1] * (size - 1)
            w_seg = (width_start * (1.0 - 0.5 * (t0 + t1)) + width_end * 0.5 * (t0 + t1)) * size
            r = max(1.1, w_seg)
            xmin = max(0, int(min(x0, x1) - r - 2))
            xmax = min(size - 1, int(max(x0, x1) + r + 2))
            ymin = max(0, int(min(y0, y1) - r - 2))
            ymax = min(size - 1, int(max(y0, y1) + r + 2))
            if xmin >= xmax or ymin >= ymax:
                continue
            gx = np.arange(xmin, xmax + 1, dtype=np.float32)[None, :]
            gy = np.arange(ymin, ymax + 1, dtype=np.float32)[:, None]
            dx, dy = x1 - x0, y1 - y0
            seg_len2 = dx * dx + dy * dy + 1e-6
            proj = np.clip(((gx - x0) * dx + (gy - y0) * dy) / seg_len2, 0.0, 1.0)
            dist = np.hypot(gx - (x0 + proj * dx), gy - (y0 + proj * dy))
            val = np.clip(1.0 - dist / r, 0.0, 1.0)
            val = val * val * (3.0 - 2.0 * val) * strength * (1.0 - 0.82 * (t0 + proj * (t1 - t0)) ** 2)
            sub = vein[ymin:ymax + 1, xmin:xmax + 1]
            np.maximum(sub, val, out=sub)

    def grow_vein(panel, start, angle, length, width, strength, depth):
        # Work in bay coordinates so branches stay between their own spars.
        # Carry each daughter's first tangent out of its parent vessel.
        steps = max(7, int(length * 45))
        turn = 0.0
        x, y = start
        path = [map_wing_uv(panel, x, y)]
        forks = set(rng.choice(range(2, steps - 2), size=min(steps - 4, depth + 1),
                               replace=False)) if depth else set()
        for step in range(steps):
            turn = 0.65 * turn + rng.normal(0.0, 0.068)
            angle += turn
            x += math.cos(angle) * length / steps * 1.6
            y += math.sin(angle) * length / steps
            path.append(map_wing_uv(panel, np.clip(x, 0, 1), np.clip(y, 0, 1)))
            if not (0 < x < 1 and 0 < y < 1):
                break
            if step in forks:
                branch = angle + rng.choice([-1, 1]) * rng.uniform(0.48, 1.0)
                grow_vein(panel, (x, y), branch, length * rng.uniform(0.30, 0.55),
                          width * 0.57, strength * 0.80, depth - 1)
        draw_polyline(path, width, 0.00019, strength)

    for panel in range(PANELS):
        for side in (0, 1):
            # Two long vessels spring from the wrist ends of the finger spars.
            inward = 1 if side == 0 else -1
            grow_vein(panel, (side, rng.uniform(0.03, 0.16)),
                      math.pi / 2 - inward * rng.uniform(0.25, 0.48),
                      rng.uniform(0.72, 0.96), 0.0021, 0.92, 2)
            for station in range(6):
                y = (station + rng.uniform(0.35, 0.85)) / 6
                angle = math.pi / 2 - inward * rng.uniform(0.50, 1.13)
                grow_vein(panel, (side, y), angle, rng.uniform(0.25, 0.55),
                          rng.uniform(0.0012, 0.0018), 0.77, 2)
    return np.clip(vein, 0.0, 1.0)


def streak_noise(h, w, grid_y, grid_x, seed):
    """Value noise drawn out along one axis, for hair that lies one way."""
    rng = np.random.default_rng(seed)
    g = rng.random((grid_y + 1, grid_x + 1), dtype=np.float32)
    y = np.linspace(0, grid_y - 1e-4, h, dtype=np.float32)
    x = np.linspace(0, grid_x - 1e-4, w, dtype=np.float32)
    yi, xi = y.astype(np.int32), x.astype(np.int32)
    yf, xf = y - yi, x - xi
    yf = yf * yf * (3.0 - 2.0 * yf)
    xf = xf * xf * (3.0 - 2.0 * xf)
    top = g[yi[:, None], xi[None, :]] * (1.0 - xf[None, :]) + g[yi[:, None], xi[None, :] + 1] * xf[None, :]
    bot = g[yi[:, None] + 1, xi[None, :]] * (1.0 - xf[None, :]) + g[yi[:, None] + 1, xi[None, :] + 1] * xf[None, :]
    return top * (1.0 - yf[:, None]) + bot * yf[:, None]


def generate_wing_textures():
    """Generate 2048x2048 PBR wing textures calibrated to the Tripo ear & coat palette:
    - Measured Tripo ear/tail peach: sRGB (0.746, 0.581, 0.442)
    - Measured Tripo pale-ash coat:  sRGB (0.686, 0.631, 0.563)

    The membrane is skin, not plastic: leathery, finely crinkled, mottled, rough
    throughout (0.46 to 0.89) and thin enough between the bones to let the sun
    through. wing-orm.png carries R = ambient occlusion, G = roughness and
    B = how much of the light the skin stops (0 clear membrane, 1 bone or fur),
    which the runtime reads for back-lighting.
    """
    N = TEX_SIZE
    print(f"Generating {N}x{N} ear-palette-matched PBR wing textures...")
    ux = np.linspace(0.0, 1.0, N, dtype=np.float32)[None, :]
    vy = np.linspace(0.0, 1.0, N, dtype=np.float32)[:, None]

    panel_f = np.clip((ux - UV_LEFT) / UV_WIDTH, 0.0, 1.0) * PANELS
    across = panel_f - np.floor(panel_f)
    reach = np.clip((vy - 0.02) / 0.96, 0.0, 1.0)
    seam = np.minimum(across, 1.0 - across)

    macro = fbm_2d(N, N, [6, 12, 24, 48], seed=101)
    micro = fbm_2d(N, N, [48, 96, 192], seed=202)
    pores = fbm_2d(N, N, [256, 512], seed=303)
    blotch = fbm_2d(N, N, [10, 20, 40], seed=404)
    veins = paint_branching_veins(N)

    # Elastic fibres: fine wrinkles that run round the wrist and a fainter set
    # along the fingers. They slacken into broader folds near the body.
    slack = 1.0 - np.clip((reach - 0.10) / 0.55, 0.0, 1.0)
    rings = 0.5 + 0.5 * np.sin(reach * (150.0 - 60.0 * slack) + macro * 24.0 + micro * 5.0 + np.sin(across * math.pi) * 5.0)
    fibres = 0.5 + 0.5 * np.sin(panel_f * 2.0 * math.pi * 13.0 + micro * 7.0 + reach * 3.0)
    crinkle = (0.62 * rings ** 2 + 0.38 * fibres ** 2) * (0.55 + 0.45 * micro)

    # Finger bones occupy the boundaries up to digit II.
    spar_dist = seam * np.maximum(reach, 0.08)
    spar_mask = np.clip(1.0 - (spar_dist - 0.003) / 0.016, 0.0, 1.0)
    spar_mask = spar_mask * spar_mask * (3.0 - 2.0 * spar_mask)
    # Skin thickens toward each bone for a little way beyond it.
    spar_skirt = np.clip(1.0 - (spar_dist - 0.003) / 0.060, 0.0, 1.0) ** 2

    finger_bay = np.clip(5.50 - panel_f, 0.0, 1.0)
    spar_mask *= finger_bay
    spar_skirt *= finger_bay

    leading = np.clip((panel_f - 4.88) / 0.42, 0.0, 1.0)
    leading = leading * leading * (3.0 - 2.0 * leading)

    # Pale-ash fur runs out over the arm and the flank root and breaks up into
    # the membrane in streaks, the way hair thins over skin.
    streaks = streak_noise(N, N, 34, 1150, seed=505)
    # Comb fine hairs into changing locks across both the arm and its web.
    strand_x = np.mod(np.arange(N)[None, :] + ((macro - 0.5) * 39).astype(int), N)
    streaks = np.take_along_axis(streaks, strand_x, axis=1)
    arm_fur = np.clip(1.0 - panel_f / (0.46 + 0.48 * reach), 0.0, 1.0) * (0.58 + 0.42 * np.clip(reach / 0.36, 0.0, 1.0))
    flank_fur = np.clip(1.0 - np.abs(panel_f - 1.0) / 0.46, 0.0, 1.0) * np.clip((reach - 0.54) / 0.46, 0.0, 1.0)
    body_fur = np.clip(1.0 - panel_f / 1.12, 0.0, 1.0) * np.clip((reach - 0.68) / 0.28, 0.0, 1.0)
    fur_blend = np.maximum(arm_fur, np.maximum(flank_fur * 0.80, body_fur))
    fur_blend = np.clip(fur_blend * 1.38 + (streaks - 0.52) * 0.72 * np.clip(fur_blend * 4.0, 0.0, 1.0), 0.0, 1.0)
    fur_blend = fur_blend * fur_blend * (3.0 - 2.0 * fur_blend)
    rim = np.clip((reach - 0.955) / 0.045, 0.0, 1.0)

    # Project a curved stripe in the wing planform. A single continuous
    # marking meets both the leading edge and the scalloped trailing hem.
    column = np.minimum(panel_f.astype(int), PANELS - 1)
    rim_u = panel_f - column
    rim_xz = np.array([(r.x, r.z) for r in WING_RIM], dtype=np.float32)
    hem_xz = rim_xz[column] * (1.0 - rim_u[..., None]) + rim_xz[column + 1] * rim_u[..., None]
    dx, dz = hem_xz[..., 0] - WING_WRIST.x, hem_xz[..., 1] - WING_WRIST.z
    notch = WING_SCALLOP * np.sin(math.pi * rim_u) * ((column >= 1) & (column <= 4))
    radial = reach * (1.0 - notch / np.hypot(dx, dz))
    span = WING_WRIST.x + dx * radial
    chord = WING_WRIST.z + dz * radial
    stripe = span + 0.65 * chord + 0.75 * chord ** 2 + 0.005 * (micro - 0.5)
    half_width = 0.036 + 0.009 * np.cos(chord * 13.0)
    band_raw = np.clip((half_width - np.abs(stripe - 0.748)) / 0.022 + 0.5, 0.0, 1.0)
    outer_band = band_raw * band_raw * (3.0 - 2.0 * band_raw)

    thin = np.clip((reach - 0.08) / 0.70, 0.0, 1.0) * np.clip((seam - 0.04) / 0.32, 0.0, 1.0)
    freckle = np.clip((blotch - 0.60) / 0.12, 0.0, 1.0) * (0.5 + 0.5 * micro)

    # --- 1. Painterly sRGB albedo matched to the Tripo ear and pale-ash coat ---
    c_deep = np.array([0.66, 0.43, 0.285], dtype=np.float32)    # warm tanned hide near arm and wrist
    c_mid  = np.array([0.88, 0.63, 0.435], dtype=np.float32)    # the Tripo ear's warm apricot
    c_glow = np.array([0.96, 0.76, 0.55], dtype=np.float32)     # the clear middle of each panel
    c_vein = np.array([0.52, 0.295, 0.185], dtype=np.float32)   # warm organic ear-style veins
    c_band = np.array([0.33, 0.205, 0.138], dtype=np.float32)   # softly feathered umber outer band
    c_spar = np.array([0.56, 0.365, 0.245], dtype=np.float32)   # warm caramel anatomical finger tendons
    c_fur  = np.array([0.655, 0.598, 0.528], dtype=np.float32)  # matched pale-ash shoulder coat
    c_spot = np.array([0.58, 0.41, 0.30], dtype=np.float32)     # subtle organic mottling

    t_skin = np.clip(0.35 + 0.24 * macro + 0.30 * reach + 0.06 * micro, 0.0, 1.0)[..., None]
    alb = c_deep * (1.0 - t_skin) + c_mid * t_skin
    glow_w = (0.68 * thin)[..., None]
    alb = alb * (1.0 - glow_w) + c_glow * glow_w
    alb *= (0.86 + 0.28 * macro[..., None]) * (0.94 + 0.12 * micro[..., None])
    alb *= (1.0 - 0.05 * crinkle * (1.0 - spar_mask))[..., None]

    spot_w = (0.10 * freckle * (1.0 - spar_mask))[..., None]
    alb = alb * (1.0 - spot_w) + c_spot * spot_w

    v_w = np.clip(veins * 0.78 * (1.0 - 0.45 * spar_mask), 0.0, 0.72)[..., None]
    alb = alb * (1.0 - v_w) + c_vein * v_w

    b_w = np.clip(outer_band * (0.78 + 0.07 * micro), 0.0, 0.85)[..., None]
    alb = alb * (1.0 - b_w) + c_band * b_w

    bone_w = np.clip(np.maximum(spar_mask * 0.58, np.maximum(0.08 * leading * reach, rim * 0.24)) + 0.22 * spar_skirt, 0.0, 0.64)[..., None]
    alb = alb * (1.0 - bone_w) + c_spar * bone_w

    # Fawn knuckles carry a soft highlight out into the warm digits.
    knuckle_w = (0.48 * spar_mask * np.clip(1.0 - reach / 0.42, 0, 1))[..., None]
    alb = alb * (1.0 - knuckle_w) + c_fur * knuckle_w

    fur_w = np.clip(fur_blend * 0.96, 0.0, 0.97)[..., None]
    fur_col = c_fur * (0.82 + 0.28 * streaks[..., None] + 0.10 * macro[..., None])
    alb = alb * (1.0 - fur_w) + fur_col * fur_w

    # Occlusion is small on a sheet this thin. It goes into the colour as well,
    # because the runtime reads the blue channel in its place.
    ao = np.clip(1.0 - 0.11 * spar_skirt * (1.0 - spar_mask) - 0.06 * veins - 0.05 * crinkle, 0.76, 1.0)
    alb = np.clip(alb * (0.92 + 0.08 * ao[..., None]), 0.0, 1.0)

    # --- 2. Height -> tangent-space NormalGL: bones, veins and the crinkle ---
    height = (0.28 * spar_mask + 0.09 * spar_skirt + 0.15 * veins
              + 0.022 * crinkle * (1.0 - spar_mask) * (1.0 - 0.6 * fur_blend)
              + 0.024 * micro + 0.012 * pores + 0.05 * streaks * fur_blend)
    dh_dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 6.0
    dh_dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 6.0
    nx, ny, nz = -dh_dx, -dh_dy, np.ones_like(height)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz)
    nrm = np.clip(np.stack([nx / nlen * 0.5 + 0.5, ny / nlen * 0.5 + 0.5, nz / nlen * 0.5 + 0.5], axis=-1), 0.0, 1.0)

    # --- 3. ORM: occlusion, a matt leathery roughness, and opacity to light ---
    rough = (0.58 + 0.14 * (micro - 0.5) + 0.07 * (crinkle - 0.4) + 0.05 * (pores - 0.5)
             + 0.05 * veins - 0.05 * spar_mask + 0.22 * fur_blend + 0.04 * freckle)
    rough = np.clip(rough, 0.46, 0.89)
    stops = np.zeros((N, N), dtype=np.float32)
    for layer in (0.64 * spar_mask, 0.34 * spar_skirt, 0.68 * veins, fur_blend, 0.09 * leading,
                  0.45 * rim, 0.74 * outer_band, 0.10 * freckle):
        stops = np.maximum(stops, layer)
    stops = np.clip(0.055 + 0.90 * stops + 0.05 * (blotch - 0.5) + 0.03 * crinkle, 0.0, 1.0)
    orm = np.stack([ao, rough, stops], axis=-1)
    print(f"  roughness {rough.min():.3f}..{rough.max():.3f}, mean {rough.mean():.3f}")

    def save_png(arr_rgb, path, colorspace="sRGB"):
        rgba = np.ones((N, N, 4), dtype=np.float32)
        rgba[..., :3] = arr_rgb
        img = bpy.data.images.new(path.name, N, N, alpha=False)
        img.colorspace_settings.name = colorspace
        img.pixels.foreach_set(rgba.ravel())
        img.filepath_raw = str(path)
        img.file_format = "PNG"
        img.save()
        bpy.data.images.remove(img)
        print(f"  Wrote {path} ({N}x{N})")

    save_png(alb, CR_DIR / "wing-albedo.png", "sRGB")
    save_png(nrm, CR_DIR / "wing-normal.png", "Non-Color")
    save_png(orm, CR_DIR / "wing-orm.png", "Non-Color")


def build_wing_mesh():
    """High-resolution smooth scalloped bat-wing membrane + sleek tapered anatomical bones."""
    verts = []
    tris = []

    def add_v(pos, normal, u_rig, v_rig, texU, texV, boneFlag=0.0, offU=0.0, offV=0.0, offN=0.0):
        idx = len(verts)
        verts.append((
            pos.copy(), normal.normalized(),
            float(u_rig), float(v_rig),
            float(texU), float(texV),
            float(boneFlag), float(offU), float(offV), float(offN),
        ))
        return idx

    def emit_quad(a, b, c, d):
        tris.append((a, b, c))
        tris.append((a, c, d))

    # 1. Smooth high-res quad membrane (16x16 per panel -> silky curves, zero faceting!)
    ACROSS, ALONG = 16, 16
    for hand in (-1.0, 1.0):
        for panel in range(PANELS):
            grid = [[0] * (ACROSS + 1) for _ in range(ALONG + 1)]
            for j in range(ALONG + 1):
                v = j / float(ALONG)
                for k in range(ACROSS + 1):
                    u = k / float(ACROSS)
                    p, tu, tv, n = wing_frame(panel, u, v, hand)
                    u_rig = float(panel) + SEAM + u * (1.0 - 2.0 * SEAM)
                    texU, texV = map_wing_uv(panel, u, v)
                    grid[j][k] = add_v(p, n, u_rig, v, texU, texV, 0.0, 0.0, 0.0, 0.0)
            for j in range(ALONG):
                for k in range(ACROSS):
                    a, b = grid[j][k], grid[j][k + 1]
                    c, d = grid[j + 1][k + 1], grid[j + 1][k]
                    if hand > 0:
                        emit_quad(a, b, c, d)
                    else:
                        emit_quad(a, d, c, b)

    # 2. Sleek tapered anatomical wing skeleton welded seamlessly to the membrane
    def add_sculpted_tube(hand, panel, u_const, v_stations, radii_u, radii_n, sides=10):
        rings = []
        u_rig = float(panel) + SEAM + u_const * (1.0 - 2.0 * SEAM)
        stations = [(v, ru, rn, 0.0) for v, ru, rn in zip(v_stations, radii_u, radii_n)]
        if panel == 0:
            # A rounded carpus encloses the roots of all four metacarpals.
            stations[:0] = [(0.0, 0.0002, 0.0002, -0.007), (0.0, 0.0040, 0.0036, -0.005),
                            (0.0, 0.0048, 0.0042, -0.002)]
        for v, ru, rn, axial in stations:
            ru, rn = ru * BONE_GIRTH, rn * BONE_GIRTH
            p_base, tu, tv, n = wing_frame(panel, u_const, v, hand)
            tu_sym = tu * hand
            ring = []
            for k in range(sides):
                ang = (2.0 * math.pi * k) / sides
                ca, sa = math.cos(ang), math.sin(ang)
                offU, offN = ca * ru, sa * rn
                p = p_base + tu_sym * offU + tv * axial + n * offN
                vn = (tu_sym * ca + n * sa).normalized()
                texU, texV = map_wing_uv(panel, u_const, v)
                texU -= 0.0014 * (0.5 + 0.5 * ca)
                if panel == 0:
                    texU = 0.002 + (UV_LEFT - 0.005) * (0.5 + 0.5 * ca)
                ring.append(add_v(p, vn, u_rig, v, texU, texV, 1.0, offU, axial, offN))
            rings.append(ring)
        for i in range(len(rings) - 1):
            r0, r1 = rings[i], rings[i + 1]
            for k in range(sides):
                kn = (k + 1) % sides
                if hand > 0:
                    emit_quad(r0[k], r0[kn], r1[kn], r1[k])
                else:
                    emit_quad(r0[k], r1[k], r1[kn], r0[kn])

    for hand in (-1.0, 1.0):
        # Sleek furred upper arm & slender forearm (tapers cleanly into shoulder & wrist, ZERO stub!)
        arm_v = [i / 20.0 for i in range(21)]
        arm_ru, arm_rn = [], []
        for v in arm_v:
            base_r = 0.0033 + 0.0046 * v + 0.0015 * math.exp(-((v - 0.70) / 0.16) ** 2)
            wrist_b = 0.0008 * math.exp(-(v / 0.08) ** 2)
            cap = max(0.04, 1.0 - max(0.0, (v - 0.84) / 0.16) ** 2)
            r = (base_r + wrist_b) * cap
            arm_ru.append(r)
            arm_rn.append(r * 0.74)
        add_sculpted_tube(hand, 0, 0.0, arm_v, arm_ru, arm_rn, sides=12)

        # 4 slender curved bat-finger spars
        finger_specs = [
            (1, 1.0, 0.0038, 0.0011),
            (2, 1.0, 0.0043, 0.0012),
            (3, 1.0, 0.0048, 0.0014),
            (4, 1.0, 0.0055, 0.0016),
        ]
        f_v = [i / 14.0 for i in range(15)]
        for pan, uc, r_root, r_tip in finger_specs:
            f_ru, f_rn = [], []
            for v in f_v:
                taper = (1.0 - v) ** 0.72
                knuckle = 1.0 + 0.12 * math.exp(-((v - 0.36) / 0.05) ** 2) + 0.09 * math.exp(-((v - 0.70) / 0.05) ** 2)
                r = (r_tip * min(1.0, (1.0 - v) / 0.085) + (r_root - r_tip) * taper + 0.00010) * knuckle
                f_ru.append(r)
                f_rn.append(r * 0.82)
            add_sculpted_tube(hand, pan, uc, f_v, f_ru, f_rn, sides=8)

        # Slender leading-edge tendon
        add_sculpted_tube(
            hand, 5, 1.0,
            [0.0, 0.25, 0.50, 0.75, 1.0],
            [0.0046, 0.0037, 0.0028, 0.0019, 0.0012],
            [0.0040, 0.0032, 0.0024, 0.0017, 0.0010],
            sides=8,
        )

        # Delicate symmetric climbing thumb-claw at wrist
        claw_steps = [
            (0.000,  0.000, 0.000, 0.0034),
            (0.008, -0.002, 0.006, 0.0028),
            (0.017, -0.003, 0.012, 0.0019),
            (0.024, -0.002, 0.014, 0.0011),
            (0.029,  0.001, 0.011, 0.0002),
        ]
        p_w = WING_WRIST.copy()
        tu_sym = mathutils.Vector((0.4038, 0.1576, -0.9012)).normalized()
        n_w = (HAND_NORMAL - tu_sym * tu_sym.dot(HAND_NORMAL)).normalized()
        tv_w = tu_sym.cross(n_w)
        for axis in (p_w, tu_sym, n_w, tv_w):
            axis.x *= hand
        u_rig_w = SEAM
        claw_rings = []
        for du_c, dv_c, dn_c, rc in claw_steps:
            ring = []
            for k in range(6):
                ang = 2.0 * math.pi * k / 6.0
                ca, sa = math.cos(ang), math.sin(ang)
                ou, ov, on = du_c, dv_c + ca * rc, dn_c + sa * rc
                p = p_w + tu_sym * ou + tv_w * ov + n_w * on
                vn = (tv_w * ca + n_w * sa).normalized()
                ring.append(add_v(p, vn, u_rig_w, 0.0, map_wing_uv(4, 0, 0)[0], 0.38, 2.0 + k / 6.0, ou, ov, on))
            claw_rings.append(ring)
        for i in range(len(claw_rings) - 1):
            r0, r1 = claw_rings[i], claw_rings[i + 1]
            for k in range(6):
                kn = (k + 1) % 6
                if hand > 0:
                    emit_quad(r0[k], r0[kn], r1[kn], r1[k])
                else:
                    emit_quad(r0[k], r1[k], r1[kn], r0[kn])

    print(f"Built sleek high-res 3D wing pair: {len(verts)} verts, {len(tris)} tris")
    out_v = [
        struct.pack(
            "<3f3f2f2ff3f",
            p.x, p.y, p.z, n.x, n.y, n.z,
            u_rig, v_rig, texU, texV, boneFlag, offU, offV, offN,
        )
        for (p, n, u_rig, v_rig, texU, texV, boneFlag, offU, offV, offN) in verts
    ]
    out_t = [struct.pack("<3I", a, b, c) for (a, b, c) in tris]
    bin_path = CR_DIR / "runner-wings.bin"
    bin_path.write_bytes(
        b"CRW1" + struct.pack("<II", len(verts), len(tris)) + b"".join(out_v) + b"".join(out_t)
    )
    print(f"Wrote {bin_path} ({bin_path.stat().st_size} bytes)")
    return verts, tris


def save_blender(verts, tris):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    b_verts = [(p.x, p.z, p.y) for (p, *_rest) in verts]
    mesh = bpy.data.meshes.new("CliffRunnerWingsMesh")
    mesh.from_pydata(b_verts, [], tris)
    uv_layer = mesh.uv_layers.new(name="UVMap")
    for poly in mesh.polygons:
        poly.use_smooth = True
        for li in poly.loop_indices:
            vi = mesh.loops[li].vertex_index
            uv_layer.data[li].uv = (verts[vi][4], verts[vi][5])
    mesh.update()
    obj = bpy.data.objects.new("CliffRunnerWings", mesh)
    bpy.context.scene.collection.objects.link(obj)
    mat = bpy.data.materials.new("CliffRunnerWingMat")
    if bpy.app.version < (5, 0, 0):
        mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    def image_node(name, colorspace):
        node = nt.nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(str(CR_DIR / name))
        node.image.colorspace_settings.name = colorspace
        return node

    albedo = image_node("wing-albedo.png", "sRGB")
    normal = image_node("wing-normal.png", "Non-Color")
    orm = image_node("wing-orm.png", "Non-Color")
    channels = nt.nodes.new("ShaderNodeSeparateColor")
    bump = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(normal.outputs["Color"], bump.inputs["Color"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(orm.outputs["Color"], channels.inputs["Color"])
    nt.links.new(channels.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(albedo.outputs["Color"], bsdf.inputs["Base Color"])
    skin = nt.nodes.new("ShaderNodeBsdfTranslucent")
    nt.links.new(albedo.outputs["Color"], skin.inputs["Color"])
    nt.links.new(bump.outputs["Normal"], skin.inputs["Normal"])
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(channels.outputs["Blue"], mix.inputs[0])
    nt.links.new(skin.outputs[0], mix.inputs[1])
    nt.links.new(bsdf.outputs[0], mix.inputs[2])
    # Keep some reflected light even where the sheet transmits freely.
    surface = nt.nodes.new("ShaderNodeMixShader")
    surface.inputs[0].default_value = 0.46
    nt.links.new(bsdf.outputs[0], surface.inputs[1])
    nt.links.new(mix.outputs[0], surface.inputs[2])
    nt.links.new(surface.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    obj.data.materials.append(mat)
    bpy.ops.file.pack_all()
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(CR_DIR / "runner-wings.blend"))


def main():
    generate_wing_textures()
    verts, tris = build_wing_mesh()
    save_blender(verts, tris)


if __name__ == "__main__":
    main()
