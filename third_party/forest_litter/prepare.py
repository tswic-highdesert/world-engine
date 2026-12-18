"""Pack the creek's CC0 forest-floor scans into the native 2K material array."""
import argparse
from pathlib import Path
import sys

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from prepare_scan import source_image, write_pack


SOURCE = "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/4k/leaves_forest_ground"
CHECKSUMS = {
    "diff": "72607dc2c0b66eb762c42b8016c0c512",
    "nor_gl": "f2174acea705ec7d7afab6c607532a0c",
    "rough": "6fb7dbdcc3e0a56b405f26e98c9ccbf2",
    "disp": "86dea70f44b1d37df3885a833b33bca7",
}


def levels(color, normal, rough, height, earth):
    while True:
        x, y, _ = normal.split()
        yield (Image.merge("RGBA", (*color.split(), rough)),
               Image.merge("RGBA", (height, y, height, x)),
               earth)
        if color.width == 1:
            break
        dims = (color.width // 2, color.height // 2)
        color, normal, rough, height, earth = [
            im.resize(dims, Image.Resampling.BOX) for im in (color, normal, rough, height, earth)
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("build/scan-cache"))
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    maps = []
    for name, checksum in CHECKSUMS.items():
        record = {"url": f"{SOURCE}/leaves_forest_ground_{name}_4k.jpg", "md5": checksum}
        image = source_image(record, args.cache, scalar=name in ("rough", "disp"))
        if image.size != (4096, 4096):
            raise ValueError(f"Expected the registered 4K source for {name}")
        maps.append(image.resize((2048, 2048), Image.Resampling.LANCZOS))
    earth_url = "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/brown_mud"
    def earth_source(channel, checksum):
        url = f"{earth_url}/brown_mud_{channel}_2k.jpg"
        image = source_image({"url": url, "md5": checksum}, args.cache)
        if image.size != (2048, 2048):
            raise ValueError(f"Expected the registered 2K source for brown mud {channel}")
        return image

    earth = earth_source("diff", "d0c4ee4434b871483e28ad9caecdc54c").convert("RGBA")
    earth.putalpha(earth_source("disp", "26b697b6d04429978ce27171f27fdc15").convert("L"))
    write_pack(Path(__file__).with_name("creek_litter.ktx"), 2048, levels(*maps, earth))


if __name__ == "__main__":
    main()
