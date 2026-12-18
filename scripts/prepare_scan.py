#!/usr/bin/env python3
"""Bake pinned CC0 scans to mipmapped KTX1 arrays (BC3 albedo/roughness and DXT5nm)."""

import argparse
import hashlib
import io
import json
import struct
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image


def source_image(record, cache, scalar=False):
    dest = cache / Path(record["url"]).name
    if not dest.exists():
        req = Request(
            record["url"], headers={"User-Agent": "CustomWorldEngine-AssetWorkshop/1.0"}
        )
        with urlopen(req, timeout=120) as response:
            data = response.read()
        if hashlib.md5(data).hexdigest() != record["md5"]:
            raise ValueError(f"Upstream {dest.name} differs from pinned scan")
        dest.write_bytes(data)
    elif hashlib.md5(dest.read_bytes()).hexdigest() != record["md5"]:
        raise ValueError(f"Cached {dest.name} differs from pinned scan")
    with Image.open(dest) as im:
        if scalar and im.mode.startswith("I"):
            result = im.point(lambda x: x / 257).convert("L")
        else:
            result = im.convert("RGB").getchannel("R") if scalar else im.convert("RGB")
    return result.transpose(Image.Transpose.FLIP_TOP_BOTTOM)


def bc3(im):
    # Pillow's DDS encoder exposes the BC3 block stream after its 128-byte header.
    padded = im
    if im.width < 4:
        padded = im.resize((4, 4), Image.Resampling.NEAREST)
    dest = io.BytesIO()
    padded.save(dest, "DDS", pixel_format="DXT5")
    data = dest.getvalue()
    assert data[:4] == b"DDS " and data[84:88] == b"DXT5"
    return data[128:]


def write_pack(path, size, mipmaps):
    tmp = path.with_suffix(".ktx.tmp")
    with tmp.open("wb") as out:
        out.write(b"\xabKTX 11\xbb\r\n\x1a\n")
        # GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, RGBA base, three array elements.
        out.write(
            struct.pack(
                "<13I",
                0x04030201,
                0,
                1,
                0,
                0x83F3,
                0x1908,
                size,
                size,
                0,
                3,
                1,
                size.bit_length(),
                0,
            )
        )
        for layer_images in mipmaps:
            layers = [bc3(im) for im in layer_images]
            out.write(struct.pack("<I", sum(map(len, layers))))
            for layer in layers:
                out.write(layer)
    tmp.replace(path)


def bake(spec, path, cache):
    color, normal, rough, height = [
        source_image(spec["maps"][k], cache, k in ("roughness", "height"))
        for k in ("albedo", "normal", "roughness", "height")
    ]
    size = spec["size"]
    if any(im.size != (size, size) for im in (color, normal, rough, height)):
        raise ValueError("Expected square, registered source maps")
    # Both displacement stages use the same scan range. Clip the outer
    # 0.3 percent at either end to avoid calibrating from a single outlier.
    hist = height.histogram()

    def percentile(limit):
        count = 0
        for value, freq in enumerate(hist):
            count += freq
            if count >= limit * size * size:
                return value

    low, high = percentile(0.003), percentile(0.997)
    if low >= high:
        raise ValueError("Height scan has no relief")
    height = height.point(lambda x: (x - low) * 255 / (high - low))
    coarse = height.resize((32, 32), Image.Resampling.BOX)
    # The engine reads the tiny row-major UNORM tile directly when building
    # vertices. Row zero is the OpenGL UV origin for both files.
    path.with_suffix(".r8").write_bytes(coarse.tobytes())
    # Resample with periodic borders, matching the CPU's bilinear repeat.
    padded = Image.new("L", (34, 34))
    for y in (-32, 0, 32):
        for x in (-32, 0, 32):
            padded.paste(coarse, (x + 1, y + 1))
    pad = size // 32
    lowpass = padded.resize(
        (size + 2 * pad, size + 2 * pad), Image.Resampling.BILINEAR
    ).crop((pad, pad, pad + size, pad + size))
    def levels(color, rough, normal, height, lowpass):
        while True:
            x, y, _ = normal.split()
            # Independent BC3 axes for tangent X and Y. The third layer
            # carries the full height in alpha and mesh-scale height in RGB.
            exterior = Image.merge("RGBA", (*color.split(), rough))
            relief = Image.merge("RGBA", (y, y, y, x))
            depth = Image.merge("RGBA", (lowpass, lowpass, lowpass, height))
            yield exterior, relief, depth
            if color.width == 1:
                break
            dims = (color.width // 2, color.height // 2)
            color, rough, normal, height, lowpass = [
                im.resize(dims, Image.Resampling.BOX)
                for im in (color, rough, normal, height, lowpass)
            ]
    write_pack(path, size, levels(color, rough, normal, height, lowpass))
    print(f"{path}: {path.stat().st_size:,} bytes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("build/scan-cache"))
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    specs = json.loads(args.manifest.read_text())
    with tempfile.TemporaryDirectory(dir=args.manifest.parent) as folder:
        stage = Path(folder)
        for name, spec in specs.items():
            bake(spec, stage / (name + ".ktx"), args.cache)
        for name in specs:
            for ext in (".ktx", ".r8"):
                (stage / (name + ext)).replace(args.manifest.with_name(name + ext))


if __name__ == "__main__":
    main()
