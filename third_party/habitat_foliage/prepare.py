"""Rectify photographed plant tissue into four registered habitat material charts."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

DEST = Path(__file__).resolve().parent
# Left margin, midrib and right margin at each station, in 512px proof coordinates.
# The central column of every resulting chart follows the tissue's growth axis.
CHARTS = (
    ('grass_medium_02', [
        ((480,475),(481,475),(482,475)), ((470,397),(475,397),(480,397)),
        ((468,314),(475,314),(481,314)), ((467,241),(474,241),(481,241)),
        ((469,172),(475,172),(479,172)), ((473,140),(476,140),(478,140))]),
    ('fern_02', [
        ((81.1,418.7),(81.6,417.5),(82,415.9)), ((84.5,421.8),(85,418.6),(85.7,413.1)),
        ((89,423.4),(90,420.2),(91.4,415.3)), ((93.3,425.7),(95,421.6),(96.5,417.5)),
        ((97.3,426.6),(98.8,422.7),(100,419.4)), ((101,424.4),(101.7,422.7),(101.9,421.6))]),
    ('periwinkle_plant', [
        ((178,483),(178,481),(178,479)), ((200,487),(197,472),(191,454)),
        ((226,491),(222,460),(211,438)), ((254,484),(250,449),(239,416)),
        ((284,466),(278,440),(267,412)), ((304,447),(301,430),(292,417)),
        ((309,430),(308,426),(306,422))]),
    ('periwinkle_plant', [
        ((210,176),(211,177),(212,178)), ((211,170),(218,169),(225,169)),
        ((212,160),(226,160),(241,163)), ((213,150),(231,151),(253,153)),
        ((215,139),(232,142),(255,144)), ((221,130),(234,134),(249,133)),
        ((230,130),(235,130),(241,131))]),
)


def source(record, cache):
    path = cache / Path(record['url']).name
    if not path.exists():
        req = Request(record['url'], headers={'User-Agent': 'CustomWorldEngine-AssetWorkshop/1.0'})
        with urlopen(req, timeout=60) as response:
            path.write_bytes(response.read())
    if hashlib.md5(path.read_bytes()).hexdigest() != record['md5']:
        raise ValueError(f'Scan differs from the pinned source: {path}')
    return path


def chart_grid(stations):
    stations = np.asarray(stations)
    # Space the cross sections by measured distance along the midrib.
    axis = stations[:, 1, :]
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(axis, axis=0), axis=1))]
    t = np.linspace(length[-1], 0, 496)
    rails = np.empty((3, len(t), 2))
    for rail in range(3):
        for k in range(2):
            rails[rail, :, k] = np.interp(t, length, stations[:, rail, k])
    s = np.linspace(-1, 1, 496)[None, :, None]
    center = rails[1, :, None, :]
    edge = np.where(s < 0, rails[0, :, None, :], rails[2, :, None, :])
    return center + abs(s) * (edge - center)


def sample(path, grid, mode):
    with Image.open(path) as image:
        points = grid * np.array(image.size) / 512
        image = image.convert(mode)
        # Load only the source rectangle for float interpolation.
        lo = np.floor(points.min(axis=(0, 1))).astype(int)
        hi = np.ceil(points.max(axis=(0, 1))).astype(int) + 1
        crop = np.asarray(image.crop((*lo, *hi)), dtype=np.float32) / 255
    points -= lo
    x, y = points.transpose(2, 0, 1)
    i, j = x.astype(int), y.astype(int)
    ni, nj = np.minimum(i + 1, crop.shape[1] - 1), np.minimum(j + 1, crop.shape[0] - 1)
    dx, dy = x - i, y - j
    if mode == 'RGB':
        dx, dy = dx[..., None], dy[..., None]
    return ((1-dx)*(1-dy)*crop[j,i] + dx*(1-dy)*crop[j,ni] +
            (1-dx)*dy*crop[nj,i] + dx*dy*crop[nj,ni])


def normalize_field(values, gain):
    return np.clip(.5 + gain * (values - np.median(values, axis=(0, 1))), .12, .88)


def encode(channels):
    pixels = np.rint(255 * np.clip(channels, 0, 1)).astype(np.uint8)
    return Image.fromarray(np.pad(pixels, ((8,8), (8,8), (0,0)), mode='edge'))


def bake(records, stations, cache, trace_rib):
    grid = chart_grid(stations)
    def get(key, mode='RGB'):
        return sample(source(records[key], cache), grid, mode)
    mask = get('opacity' if 'opacity' in records else 'Alpha', 'L')
    opaque = mask > .88
    if np.any(opaque.sum(axis=1) < 180):
        raise ValueError('A scan station misses the blade')
    left = np.argmax(opaque, axis=1) + 2
    right = mask.shape[1] - 3 - np.argmax(opaque[:,::-1], axis=1)
    middle = np.full(len(left), (mask.shape[1]-1) / 2)
    if trace_rib:
        # Follow the pale photographed midrib between guide points.
        pigment = get('Diffuse') @ [.2126, .7152, .0722]
        middle = 12 + np.argmax(pigment[:,12:-12], axis=1)
        middle = np.convolve(np.pad(middle, 7, mode='edge'), np.ones(15)/15, mode='valid')
    across = np.linspace(-1, 1, mask.shape[1])[None, :]
    index = middle[:,None] + abs(across) * (np.where(across<0, left[:,None], right[:,None])-middle[:,None])
    columns = np.arange(mask.shape[1])
    grid = np.stack([np.array([np.interp(row_index, columns, row[:,k])
                               for row_index, row in zip(index, grid)]) for k in range(2)], axis=2)
    coverage = get('opacity' if 'opacity' in records else 'Alpha', 'L')
    if np.mean(coverage > .75) < .995:
        raise ValueError('Fitted chart includes background')
    rgb = get('Diffuse')
    luma = rgb @ [.2126, .7152, .0722]
    # Pigment is relative to the species palette. Log contrast keeps both
    # pale fibers and the small veins in dark fern tissue.
    pigment = normalize_field(np.log(rgb+.045), .55)
    rough = normalize_field(get('Rough', 'L'), 1.2)
    normal = get('nor_gl')[:, :, :2] * 2 - 1
    # Rotate the photographed GL tangent frame into the newly fitted chart.
    along_u = np.gradient(grid, axis=1)
    along_u[:, :, 1] *= -1
    along_u /= np.maximum(1e-6, np.linalg.norm(along_u, axis=2, keepdims=True))
    along_v = np.stack((-along_u[:,:,1], along_u[:,:,0]), axis=2)
    src_v = -np.gradient(grid, axis=0)
    src_v[:,:,1] *= -1
    along_v *= np.sign(np.sum(along_v*src_v, axis=2, keepdims=True))
    nx = np.sum(normal*along_u, axis=2)
    ny = np.sum(normal*along_v, axis=2)
    if 'translucency' in records:
        light = normalize_field(np.log(.04 + get('translucency') @ [.2126,.7152,.0722]), .54)
    else:
        # Reflected veins are used as a thickness proxy for these two scans.
        light = normalize_field(-np.log(.06 + luma), .36)
    return (encode(np.dstack((pigment, rough))),
            encode(np.dstack((.5+.5*nx, .5+.5*ny, light))))


def main(cache):
    cache.mkdir(parents=True, exist_ok=True)
    sources = json.loads((DEST/'sources.json').read_text())
    sheets = (Image.new('RGBA', (1024,1024)), Image.new('RGB', (1024,1024)))
    for index, (name, stations) in enumerate(CHARTS):
        charts = bake(sources[name], stations, cache, trace_rib=index == 2)
        corner = (512*(index%2), 512*(1-index//2))
        for sheet, chart in zip(sheets, charts):
            sheet.paste(chart, corner)
    for sheet, name in zip(sheets, ('leaf_pigment.png','leaf_surface.png')):
        sheet.save(DEST/name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('build/foliage-scan-cache'))
    main(parser.parse_args().cache)
