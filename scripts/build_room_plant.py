"""Rebuild the packed model-room specimen with Blender's Python."""
import json
import math
import random
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_assets import Mesh, ROOT, rosette
from rosette_geometry import SpecimenLeaves, exterior_blades
from rosette_materials import plant_material


class FlatSurface:
    def at(self, x, z):
        return 0.0


def build():
    recipe = json.loads((ROOT / 'assets/outcrop.json').read_text())
    plant = recipe['plant']
    source = Mesh()
    leaves = SpecimenLeaves()
    rosette(source, FlatSurface(), random.Random(recipe['seed']), 0, 0,
            plant['height_m'], plant['outer_radius_m'], plant['blade_pairs'], make_blade=leaves.append)
    # Keep the holdfasts with the specimen. Loose scree belongs to the habitat.
    blade_vertices = {i for face in source.faces['blade'] for i in face}
    # The habitat mesh has separate vertices for UV seams. Weld them for volume
    # scattering, keeping corner UVs and removing walls inside unsplit midribs.
    faces = source.faces['stem'] + exterior_blades(source, blade_vertices)
    position_keys = [tuple(round(v, 7) for v in p) for p in source.positions]
    remap = {}
    unique = {}
    indices = []
    for i in sorted({i for face in faces for i in face}):
        key = position_keys[i]
        if key not in unique:
            unique[key] = len(indices)
            indices.append(i)
        remap[i] = unique[key]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh = bpy.data.meshes.new('Outcrop rosette')
    mesh.from_pydata([(x, -z, y) for x, y, z in (source.positions[i] for i in indices)],
                     [], [tuple(remap[i] for i in face) for face in faces])
    mesh.update()
    obj = bpy.data.objects.new('Outcrop rosette', mesh)
    bpy.context.collection.objects.link(obj)
    uv = mesh.uv_layers.new(name='Leaf UV')
    uv.uv.foreach_set('vector', [v for face in faces for i in face for v in leaves.uvs.get(i, source.uvs[i])])
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        for name in ('Stem', 'Blade'):
            mesh.materials.append(plant_material(folder, name, recipe['seed']))
    mesh.attributes.new('Leaf underside', 'FLOAT', 'FACE')
    mesh.attributes.new('Blade relief', 'FLOAT', 'FACE')
    underside = mesh.attributes['Leaf underside']
    relief = mesh.attributes['Blade relief']
    for face in mesh.polygons:
        face.material_index = int(face.index >= len(source.faces['stem']))
        face.use_smooth = True
        if face.material_index == 1:
            (u, v), (u1, v1), (u2, v2) = (source.uvs[i] for i in faces[face.index])
            area = (u1 - u) * (v2 - v) - (u2 - u) * (v1 - v)
            underside.data[face.index].value = float(area < 0)
            # Caps and thin rim faces have line UVs and no tangent frame.
            relief.data[face.index].value = .73 if abs(area) > 1e-10 else 0

    mesh.set_sharp_from_angle(angle=math.radians(60))
    obj.shape_key_add(name='Rest')
    fold = obj.shape_key_add(name='Fold leaves', from_mix=False)
    fold.value = 0
    wind = obj.shape_key_add(name='Bend in wind', from_mix=False)
    wind.value = 0
    for i in indices:
        j = remap[i]
        x, y, z = mesh.vertices[j].co
        along = source.uvs[i][1]
        if i in blade_vertices:
            weight = along ** 1.5
            fold.data[j].co = (x * (1 - .70 * weight), y * (1 - .70 * weight),
                               z + .52 * math.hypot(x, y) * weight)
        height = max(0, z) / plant['height_m']
        bend = height ** 1.7 * .24 + (.23 * along ** 2 if i in blade_vertices else 0)
        wind.data[j].co += Vector((bend, -.34 * bend, -.17 * bend))
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(ROOT / 'assets/plants/outcrop-rosette.blend'),
                               compress=True)


if __name__ == '__main__':
    build()
