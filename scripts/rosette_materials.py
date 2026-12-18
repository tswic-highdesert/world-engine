"""Build the scanned leaf shader and bake the rosette's fibrous stem material."""
import math
import struct
import zlib
from pathlib import Path

import numpy as np

SCAN = Path(__file__).resolve().parents[1] / 'third_party/rosette_leaves'


def smooth_noise(x, y, frequency_x, frequency_y, seed):
    """Bilinear value noise with smooth first derivatives, sampled in leaf space."""
    x, y = x * frequency_x, y * frequency_y
    ix, iy = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    fx, fy = x - ix, y - iy
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    table = np.random.default_rng(seed).random((256, 256), dtype=np.float32)
    def corner(dx, dy):
        return table[(iy + dy) % 256, (ix + dx) % 256]
    return ((1 - fy) * ((1 - fx) * corner(0, 0) + fx * corner(1, 0)) +
            fy * ((1 - fx) * corner(0, 1) + fx * corner(1, 1)))


def stem_maps(u, v, seed):
    patches = smooth_noise(u, v, 14, 30, seed)
    fiber = smooth_noise(u + .004 * patches, v, 330, 65, seed + 1)
    pores = smooth_noise(u, v, 380, 460, seed + 2)
    ridges = .5 + .5 * np.sin(2 * math.pi * (u * 15 + .36 * patches + .14 * np.sin(5 * v)))
    fissure = np.clip((.25 - fiber) * 3.5, 0, 1)
    tone = 20 * (patches - .5) + 21 * (fiber - .5) + 14 * ridges - 19 * fissure + 8 * (pores - .5)
    rgb = (104 + tone + 12 * v, 83 + tone + 15 * v, 59 + tone + 15 * v)
    return rgb, ((.50 + .19 * pores) * 255, (.18 + .36 * ridges + .19 * fiber) * 255,
                 (.08 + .10 * patches) * 255)


def bake_stem(folder, seed):
    """Stream scanlines through the PNG Sub filter."""
    def chunk(kind, data):
        return (struct.pack('>I', len(data)) + kind + data +
                struct.pack('>I', zlib.crc32(kind + data)))
    size = 2048
    paths = [folder / f'Stem {suffix}.png' for suffix in ('Pigment', 'Surface')]
    header = struct.pack('>IIBBBBB', size, size, 8, 2, 0, 0, 0)
    with paths[0].open('wb') as pigment, paths[1].open('wb') as surface:
        streams = [(file, zlib.compressobj(6)) for file in (pigment, surface)]
        for file, _ in streams:
            file.write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header))
        u = np.arange(size, dtype=np.float32)[None, :] / (size - 1)
        for row in range(0, size, 64):
            v = 1 - np.arange(row, min(size, row + 64), dtype=np.float32)[:, None] / (size - 1)
            maps = stem_maps(u, v, seed)
            for (file, encoder), channels in zip(streams, maps):
                rgb = np.clip(np.stack(channels, axis=-1), 0, 255).round().astype(np.uint8)
                rgb[:, 1:] = rgb[:, 1:] - rgb[:, :-1]
                lines = np.empty((len(v), 1 + size * 3), dtype=np.uint8)
                lines[:, 0] = 1
                lines[:, 1:] = rgb.reshape(len(v), -1)
                compressed = encoder.compress(lines.tobytes())
                if compressed:
                    file.write(chunk(b'IDAT', compressed))
        for file, encoder in streams:
            file.write(chunk(b'IDAT', encoder.flush()) + chunk(b'IEND', b''))
    return paths


def plant_material(folder, name, seed):
    import bpy

    blade = name == 'Blade'
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    tree = material.node_tree
    shader = tree.nodes.get('Principled BSDF')
    output = tree.nodes.get('Material Output')
    shader.location = (0, 300)
    output.location = (570, 300)
    shader.inputs['Subsurface Weight'].default_value = .30 if blade else .16
    shader.inputs['Subsurface Radius'].default_value = (.72, 1.0, .37)
    shader.inputs['Subsurface Scale'].default_value = .0016
    shader.inputs['IOR'].default_value = 1.38
    shader.inputs['Coat Weight'].default_value = .16 if blade else .04
    shader.inputs['Coat Roughness'].default_value = .32

    def node(kind, label, location):
        result = tree.nodes.new(kind)
        result.label = label
        result.location = location
        return result

    def texture(path, location, color_space):
        n = node('ShaderNodeTexImage', path.stem, location)
        n.image = bpy.data.images.load(str(path))
        n.image.colorspace_settings.name = color_space
        n.image.pack()
        n.image.filepath = '//' + path.name
        return n.outputs['Color']

    if blade:
        pigment = texture(SCAN / 'Color.jpg', (-920, 600), 'sRGB')
        rough = texture(SCAN / 'Roughness.jpg', (-920, 260), 'Non-Color')
        normal = node('ShaderNodeNormalMap', 'Raised ribs and fine surface folds', (-360, 5))
        relief = node('ShaderNodeAttribute', 'Blade surface relief', (-680, -270))
        relief.attribute_name = 'Blade relief'
        tree.links.new(relief.outputs['Fac'], normal.inputs['Strength'])
        tree.links.new(texture(SCAN / 'NormalGL.jpg', (-920, -60), 'Non-Color'), normal.inputs['Color'])
        tree.links.new(normal.outputs[0], shader.inputs['Normal'])
        tree.links.new(normal.outputs[0], shader.inputs['Coat Normal'])

        underside = node('ShaderNodeAttribute', 'Lower cuticle', (-920, 950))
        underside.attribute_name = 'Leaf underside'
        matte = node('ShaderNodeMath', 'Matte lower surface', (-365, 275))
        matte.operation = 'MULTIPLY_ADD'
        tree.links.new(underside.outputs['Fac'], matte.inputs[0])
        matte.inputs[1].default_value = .15
        tree.links.new(rough, matte.inputs[2])
        tree.links.new(matte.outputs[0], shader.inputs['Roughness'])
        bloom = node('ShaderNodeMixRGB', 'Pale wax on underside', (-365, 610))
        bloom.blend_type = 'SCREEN'
        tree.links.new(underside.outputs['Fac'], bloom.inputs[0])
        tree.links.new(pigment, bloom.inputs[1])
        bloom.inputs[2].default_value = (.014, .026, .028, 1)
        tree.links.new(bloom.outputs[0], shader.inputs['Base Color'])

        material.thickness_mode = 'SLAB'
        output.inputs['Thickness'].default_value = .0015
        transmission = node('ShaderNodeBsdfTranslucent', 'Transmitted light scan', (0, 580))
        scatter = texture(SCAN / 'Scattering.jpg', (-920, -420), 'sRGB')
        tree.links.new(scatter, transmission.inputs['Color'])
        tree.links.new(normal.outputs[0], transmission.inputs['Normal'])
        mix = node('ShaderNodeMixShader', 'Surface and transmitted light', (330, 330))
        mix.inputs[0].default_value = .32
        tree.links.new(shader.outputs[0], mix.inputs[1])
        tree.links.new(transmission.outputs[0], mix.inputs[2])
        tree.links.new(mix.outputs[0], output.inputs['Surface'])
    else:
        color_path, surface_path = bake_stem(folder, seed)
        tree.links.new(texture(color_path, (-710, 490), 'sRGB'), shader.inputs['Base Color'])
        channels = node('ShaderNodeSeparateColor', 'Roughness / relief', (-435, 50))
        tree.links.new(texture(surface_path, (-710, 50), 'Non-Color'), channels.inputs[0])
        tree.links.new(channels.outputs['Red'], shader.inputs['Roughness'])
        bump = node('ShaderNodeBump', 'Longitudinal fibers', (-220, -30))
        bump.inputs['Strength'].default_value = .40
        bump.inputs['Distance'].default_value = .0007
        tree.links.new(channels.outputs['Green'], bump.inputs['Height'])
        tree.links.new(bump.outputs['Normal'], shader.inputs['Normal'])
    return material
