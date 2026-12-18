"""Pack cropped leaf scans from the two extracted ambientCG 8K-JPG archives."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

DEST = Path(__file__).resolve().parent
SIZE = 4096
# Region and traced midrib in a 550-pixel square reference. Each midrib starts at the petiole.
SPECIMENS = (
    ('014', (207, 12, 345, 240), [(272, 232), (275, 175), (276, 125), (273, 70), (267, 21)]),
    ('014', (395, 23, 521, 240), [(455, 232), (458, 170), (457, 120), (455, 71), (443, 33)]),
    ('022', (218, 16, 329, 242), [(272, 233), (274, 170), (274, 115), (276, 60), (276, 24)]),
    ('022', (50, 13, 160, 226), [(97, 218), (99, 163), (101, 106), (99, 65), (97, 20)]),
    ('022', (32, 286, 144, 516), [(89, 506), (88, 456), (88, 402), (87, 347), (87, 297)]),
)


def outline(patch, box, midrib, start):
    mask = np.asarray(patch.convert('L'))
    left, top, right, bottom = box
    x, y = np.array(midrib).T
    profile = []
    for source_y in np.linspace(y[0], y[-1], 321):
        v = (source_y - top) / (bottom - top)
        center = (np.interp(source_y, y[::-1], x[::-1]) - left) / (right - left)
        row = np.flatnonzero(mask[round(v * (SIZE - 1))] > 160)
        if len(row) < 4:
            raise ValueError(f'Missing outline at {source_y} in {box}')
        inset = min(3, .1 * (row[-1] - row[0]))
        lo, hi = row[0] + inset, row[-1] - inset
        center = np.clip(center * patch.width, lo, hi)
        profile.append([round(float(n), 6) for n in
                        ((start + lo) / SIZE, (start + center) / SIZE, (start + hi) / SIZE, 1 - v)])
    return profile


def pigment(patch, fresh, transmitted):
    # Color-grade living and senescent tissue separately. The local luminance
    # residual follows the photographed areoles, veins and silvery abrasions.
    rgb = np.asarray(patch.convert('RGB'), dtype=np.float32) / 255
    luma = patch.convert('L')
    residual = (np.asarray(luma, dtype=np.float32)
                - np.asarray(luma.filter(ImageFilter.GaussianBlur(7)), dtype=np.float32)) / 255
    r, g, b = rgb.transpose(2, 0, 1)
    green = np.clip((g - r + .03) * 5, 0, 1)
    if fresh:
        # The fresh scan has reflected color only. Thicker veins have reduced
        # transmission; their light-colored ridges remain visible in reflection.
        fine = (-1.15 if transmitted else .85) * residual
        rgb = np.stack((r * (.64 if transmitted else .53) + fine,
                        g * .86 + fine, b * .86 + .27 * g + .76 * fine), axis=-1)
    elif transmitted:
        rgb = np.stack((r * .92, g * .94, b + .13 * g * green), axis=-1)
    else:
        rgb = np.stack((r * (1 - .27 * green), g * .88, b + .24 * g * green), axis=-1)
        rgb += residual[:, :, None] * .8
    return Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))


def main(source):
    profiles = []
    for channel in ('Opacity', 'Color', 'NormalGL', 'Roughness', 'Scattering'):
        atlas = Image.new('L' if channel == 'Roughness' else 'RGB', (SIZE, SIZE))
        for i, (collection, box, midrib) in enumerate(SPECIMENS):
            fresh = collection == '014'
            original = 'Color' if fresh and channel == 'Scattering' else channel
            start, end = i * SIZE // len(SPECIMENS), (i + 1) * SIZE // len(SPECIMENS)
            with Image.open(source / f'LeafSet{collection}_8K-JPG_{original}.jpg') as image:
                patch = image.crop(tuple(round(k * image.width / 550) for k in box))
            patch = patch.resize((end - start, SIZE), Image.Resampling.LANCZOS)
            if channel == 'Opacity':
                profiles.append(outline(patch, box, midrib, start))
                continue
            if channel in ('Color', 'Scattering'):
                patch = pigment(patch, fresh, channel == 'Scattering')
            atlas.paste(patch, (start, 0))
        if channel != 'Opacity':
            atlas.save(DEST / f'{channel}.jpg', quality=95, subsampling=0)
    (DEST / 'outlines.json').write_text(json.dumps(profiles, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    main(parser.parse_args().source)
