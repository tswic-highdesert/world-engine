"""Pack registered river gravel and moss scans with periodic mipmap gutters."""
import hashlib
import io
import sys
import zipfile
from pathlib import Path
from PIL import Image

TILE = 2048
GUTTER = 32
STRIDE = TILE + 2 * GUTTER


def checked(path, algorithm, digest):
    data = Path(path).read_bytes()
    if hashlib.new(algorithm, data).hexdigest() != digest:
        raise ValueError(f"Unexpected source bytes in {path}")
    return data


def layer(color, height):
    image = Image.open(io.BytesIO(color)).convert("RGB")
    relief = Image.open(io.BytesIO(height)).convert("L")
    if image.size != (TILE, TILE) or image.size != relief.size:
        raise ValueError("Expected registered 2048-pixel maps")
    image.putalpha(relief)
    padded = Image.new("RGBA", (STRIDE, STRIDE))
    for dx in (-TILE, 0, TILE):
        for dy in (-TILE, 0, TILE):
            padded.paste(image, (GUTTER + dx, GUTTER + dy))
    return padded


def main(diffuse, displacement, moss_zip):
    gravel = layer(checked(diffuse, "md5", "c7265256e7cb4ee18d189c48e5d66f06"),
                   checked(displacement, "md5", "83489c0b87318d42dab877e79327db86"))
    archive = checked(moss_zip, "sha256", "647be620484507af3a0b09da5bdea068882a009ff51732c05231feca6a8bd103")
    with zipfile.ZipFile(io.BytesIO(archive)) as files:
        moss = layer(files.read("Moss001_2K-JPG_Color.jpg"), files.read("Moss001_2K-JPG_Displacement.jpg"))
    atlas = Image.new("RGBA", (2 * STRIDE, STRIDE))
    atlas.paste(gravel, (0, 0))
    atlas.paste(moss, (STRIDE, 0))
    atlas.save(Path(__file__).with_name("creek_surfaces.png"))


if __name__ == "__main__":
    main(*sys.argv[1:])
