"""Pack the model-room leaf atlases for the native renderer; run with Pillow and NumPy."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
from prepare_scan import write_pack
from rosette_materials import bake_stem

SCAN = Path(__file__).resolve().parents[1] / 'third_party/rosette_leaves'


def leaf_levels(color, normal, rough, transmitted):
    while True:
        x, y, _ = normal.split()
        yield (Image.merge('RGBA', (*color.split(), rough)),
               Image.merge('RGBA', (y, y, y, x)), transmitted.convert('RGBA'))
        if color.width == 1:
            return
        size = (color.width // 2, color.height // 2)
        color, normal, rough, transmitted = (im.resize(size, Image.Resampling.BOX)
                                             for im in (color, normal, rough, transmitted))


if __name__ == '__main__':
    size = 2048
    atlases = []
    for name in ('Color', 'NormalGL', 'Roughness', 'Scattering'):
        with Image.open(SCAN / (name + '.jpg')) as source:
            image = source.convert('L' if name == 'Roughness' else 'RGB')
            if image.size != (4096, 4096):
                raise ValueError('Expected registered 4K leaf scans')
            atlases.append(image.resize((size, size), Image.Resampling.LANCZOS)
                           .transpose(Image.Transpose.FLIP_TOP_BOTTOM))
    write_pack(SCAN / 'rosette.ktx', size, leaf_levels(*atlases))
    # Standard OBJ viewers and OpenGL drivers without BC3 get the same UV layout.
    atlases[0].transpose(Image.Transpose.FLIP_TOP_BOTTOM).resize(
        (512, 512), Image.Resampling.LANCZOS).save(SCAN / 'rosette.png')

    recipe = json.loads((SCAN.parents[1] / 'assets/outcrop.json').read_text())
    with TemporaryDirectory() as folder:
        pigment, surface = bake_stem(Path(folder), recipe['seed'])
        with Image.open(pigment) as color, Image.open(surface) as response:
            size = (1024, 1024)
            stem = color.resize(size, Image.Resampling.BOX)
            stem.putalpha(response.getchannel('R').resize(size, Image.Resampling.BOX))
            stem.save(SCAN / 'stem.png')
