#!/usr/bin/env python3
"""Bake the outcrop recipe into a textured, Y-up Wavefront scene in meters."""

import argparse
import json
import math
import random
import shutil
from pathlib import Path

from rosette_geometry import SCAN, SpecimenLeaves, blade, exterior_blades

ROOT = Path(__file__).resolve().parents[1]
TAU = math.tau
GOLDEN_ANGLE = math.pi * (3 - math.sqrt(5))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])


def unit(a):
    length = max(1e-12, math.sqrt(sum(x*x for x in a)))
    return tuple(x / length for x in a)


class Mesh:
    def __init__(self):
        self.positions = []
        self.uvs = []
        self.faces = {material: [] for material in ('rock', 'stem', 'blade')}

    def vertex(self, position, uv):
        self.positions.append(position)
        self.uvs.append(uv)
        return len(self.positions) - 1

    def grid(self, material, rows):
        for bottom, top in zip(rows, rows[1:]):
            for i in range(len(bottom) - 1):
                a, b, c, d = bottom[i], bottom[i+1], top[i+1], top[i]
                self.faces[material].extend(((a, d, b), (b, d, c)))

    def save(self, path, tile):
        # Keep the normal shared across rock UV seams. Each face can choose a
        # projection plane freely without forcing vertical cliffs to smear.
        normals = [[0., 0., 0.] for _ in self.positions]
        texcoords = list(self.uvs)
        rock_uv = {}
        records = []
        for material, faces in self.faces.items():
            records.append(f'usemtl {material}\n')
            for face in faces:
                a, b, c = (self.positions[i] for i in face)
                n = cross(sub(b, a), sub(c, a))
                corners = []
                for i in face:
                    for k in range(3):
                        normals[i][k] += n[k]
                    uv_index = i
                    if material == 'rock':
                        axis = max(range(3), key=lambda k: abs(n[k]))
                        key = (i, axis)
                        if key not in rock_uv:
                            x, y, z = self.positions[i]
                            u, v = ((z, y), (x, -z), (x, y))[axis]
                            rock_uv[key] = len(texcoords)
                            texcoords.append((u / tile, v / tile))
                        uv_index = rock_uv[key]
                    corners.append(f'{i+1}/{uv_index+1}/{i+1}')
                records.append('f ' + ' '.join(corners) + '\n')
        with path.open('w', encoding='ascii', newline='\n') as out:
            out.write('# Y-up, meters. Positive indices. Scanned leaves store root-to-tip wind weight in vt.w.\nmtllib outcrop.mtl\n')
            out.writelines('v %.6f %.6f %.6f\n' % p for p in self.positions)
            for uv in texcoords:
                out.write('vt ' + ' '.join(f'{v:.6f}' for v in uv) + '\n')
            out.writelines('vn %.6f %.6f %.6f\n' % unit(n) for n in normals)
            out.writelines(records)


def ledge(mesh, rng, center, radii, height, tilt):
    """Build a fractured, weathered shelf with stepped bedding planes."""
    cx, cy, cz = center
    rx, rz = radii
    sectors = 26
    phase = rng.random() * TAU
    contour = []
    for i in range(sectors):
        angle = TAU * i / sectors + rng.uniform(-0.033, 0.033)
        u, v = math.cos(angle), math.sin(angle)
        irregular = 1 + .061*math.sin(3*angle+phase) + rng.uniform(-.06, .06)
        contour.append((math.copysign(abs(u)**.77, u)*irregular,
                        math.copysign(abs(v)**.82, v)*irregular, rng.uniform(-.07, .07)))
    rings = []
    # Rings ordered from underside to crown. Differences in width give
    # individual strata recesses. The crown is triangulated into three rings.
    for radius, level in ((.72, -.20), (.98, .02), (1., .17), (.93, .21),
                          (.99, .27), (.96, .49), (.86, .55), (.91, .60),
                          (.85, .79), (.72, .91), (.48, .98), (.23, 1.)):
        row = []
        for u, v, fault in contour:
            variation = radius * rng.uniform(-.019, .019)
            x = u*(radius+variation)*rx
            z = v*(radius+variation)*rz
            y = (level + radius*fault + rng.uniform(-.012,.012))*height + x*tilt
            row.append(mesh.vertex((cx+x, cy+y, cz+z), (0, 0)))
        rings.append(row + row[:1])
    mesh.grid('rock', rings)
    for row, y, top in ((rings[0], -.22, False), (rings[-1], 1.005, True)):
        center_index = mesh.vertex((cx, cy + height*y, cz), (0, 0))
        for a, b in zip(row, row[1:]):
            mesh.faces['rock'].append((a, center_index, b) if top else (a, b, center_index))


class RockSurface:
    """Index the original ledges so attachment roots can trace the stone."""
    def __init__(self, mesh):
        self.cells = {}
        for face in mesh.faces['rock']:
            triangle = tuple(mesh.positions[i] for i in face)
            x, _, z = zip(*triangle)
            for i in range(math.floor(min(x)*4), math.floor(max(x)*4)+1):
                for j in range(math.floor(min(z)*4), math.floor(max(z)*4)+1):
                    self.cells.setdefault((i,j), []).append(triangle)

    def at(self, x, z):
        cell = (math.floor(x*4), math.floor(z*4))
        return surface_y(self.cells.get(cell, ()), x, z)


def surface_y(triangles, x, z):
    height = -math.inf
    for a, b, c in triangles:
        dx1, dz1 = b[0]-a[0], b[2]-a[2]
        dx2, dz2 = c[0]-a[0], c[2]-a[2]
        det = dx1*dz2 - dx2*dz1
        if abs(det) < 1e-11:
            continue
        bx, bz = x-a[0], z-a[2]
        u, v = (bx*dz2 - dx2*bz)/det, (dx1*bz - bx*dz1)/det
        if min(u, v, 1-u-v) >= -1e-7:
            height = max(height, a[1] + u*(b[1]-a[1]) + v*(c[1]-a[1]))
    return height


def stem(mesh, location, height, radius, lean):
    rows = []
    for j in range(13):
        t = j / 12
        radius_t = radius*(1-.89*t) * (1 + .065*math.cos(5.*TAU*t))
        row = []
        for k in range(13):
            u = k / 12
            a = TAU*u
            r = radius_t*(1 + .09*math.cos(7*a-.8*t))
            row.append(mesh.vertex((location[0]+lean[0]*t*t+r*math.cos(a),
                                    location[1]+height*t,
                                    location[2]+lean[1]*t*t+r*math.sin(a)), (u,t)))
        rows.append(row)
    mesh.grid('stem', rows)
    # Close the stalk tip where its last centimeter is exposed.
    tip = mesh.vertex((location[0]+lean[0], location[1]+height+.006, location[2]+lean[1]), (.5,1))
    for a, b in zip(rows[-1], rows[-1][1:]):
        mesh.faces['stem'].append((a, tip, b))


def holds_and_scree(mesh, surface, rng, cx, cz, height):
    # Broad holdfasts emerge above the root collar. Their fingers trace the
    # triangulated stone and disappear below the surface at their ends.
    phase = rng.random()*TAU
    base = surface.at(cx,cz)
    for arm in range(7):
        angle = phase + TAU*arm/7 + rng.uniform(-.15,.15)
        length = height*rng.uniform(.19,.42)
        turn = rng.uniform(-.72,.72)
        for fork in (0,1):
            start = .53 if fork else 0.
            rows = []
            for j in range(12):
                t = start + (1-start)*j/11
                a = angle + turn*t + .19*math.sin(math.pi*t)
                if fork:
                    a += .58*(t-start)/(1-start)
                r = length*t + .014*height
                x,z = cx+r*math.cos(a), cz+r*math.sin(a)
                rock_y = surface.at(x,z)
                if not math.isfinite(rock_y):
                    break
                width_variation = .80+.21*math.sin(phase+arm*1.4)
                thick = height*(.0015+.045*(1-t)**1.42)*width_variation*(.56 if fork else 1.)
                y = rock_y + max(0,base-rock_y)*(1-t)**3 + height*.12*(1-t)**5
                y += thick*.24-height*.004*t**5
                row = []
                for k in range(10):
                    u = k/9
                    side = thick*math.cos(TAU*u)
                    row.append(mesh.vertex((x-side*math.sin(a),y+thick*.53*math.sin(TAU*u),
                                            z+side*math.cos(a)),(u,.03*t)))
                rows.append(row)
            mesh.grid('stem',rows)
        for _ in range(2):
            a = angle+rng.uniform(-.28,.28)
            dist = length*rng.uniform(.33,1.15)
            x,z = cx+dist*math.cos(a),cz+dist*math.sin(a)
            rock_y = surface.at(x,z)
            if not math.isfinite(rock_y):
                continue
            r = height*rng.uniform(.012,.040)
            n = rng.randrange(5,8)
            row, shoulder = [], []
            for j in range(n):
                ang = TAU*j/n + a
                rr = r*rng.uniform(.79,1.21)
                dx,dz = rr*math.cos(ang)*1.4, rr*math.sin(ang)*.76
                row.append(mesh.vertex((x+dx,rock_y-.16*r,z+dz),(0,0)))
                shoulder.append(mesh.vertex((x+.68*dx,rock_y+r*rng.uniform(.17,.65),z+.78*dz),(0,0)))
            mesh.grid('rock',[row+row[:1],shoulder+shoulder[:1]])
            top = mesh.vertex((x+.24*r,rock_y+.81*r,z-.14*r),(0,0))
            for i, vi in enumerate(shoulder):
                mesh.faces['rock'].append((vi,top,shoulder[(i+1)%n]))


def rosette(mesh, surface, rng, x, z, height, radius, pairs, *, make_blade=blade):
    base = surface.at(x,z) - .038*height
    if not math.isfinite(base):
        raise ValueError('Plant anchor outside outcrop')
    lean = (height*.055, height*-.11)
    stem_height = .43*height
    stem(mesh,(x,base,z),stem_height,height*.035,lean)
    phase = rng.random()*TAU
    for i in range(pairs*2):
        age = i/(pairs*2-1)
        insertion = .09+.85*age
        anchor = (x+lean[0]*insertion**2,base+stem_height*insertion,z+lean[1]*insertion**2)
        reach = radius*(1-.65*age)*rng.uniform(.80,1.14)
        rise = height*(.40+.38*age)*rng.uniform(.84,1.13)
        make_blade(mesh, anchor, phase+i*GOLDEN_ANGLE+rng.uniform(-.16,.16),
                   reach, rise, radius*(.14+.105*math.sin(math.pi*age))*(1-.31*age),
                   height*.31*(1-age)**1.3, radius*rng.uniform(-.40,.40), age, phase+i,
                   i%3!=1 and age<.88)
    holds_and_scree(mesh,surface,rng,x,z,height)


def generate(recipe, out):
    seed = recipe['seed']
    plant = recipe['plant']
    rock = recipe['rock']
    for value in (plant['wax'], plant['tip_flex']):
        if not 0 <= value <= 1:
            raise ValueError('wax and tip_flex must lie between zero and one')
    if (not isinstance(plant['blade_pairs'], int) or not 2 <= plant['blade_pairs'] <= 64
            or min(plant['height_m'], plant['outer_radius_m'], *rock.values()) <= 0):
        raise ValueError('Dimensions must be positive; blade_pairs must be an integer from 2 to 64')
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT/'third_party'/'quarry_sky'/'sky.png', out/'sky.png')
    shutil.copyfile(ROOT/'third_party'/'teton_relief'/'relief.pgm', out/'relief.pgm')
    tree_library = ROOT / 'assets' / 'tree-bases'
    tree_maps = json.loads((tree_library / 'tree-bases.json').read_text())['materials']
    for name in {tree_maps['moss'], tree_maps['moss_normal'], 'mossy_rock.png'}:
        shutil.copyfile(ROOT/'third_party'/'root_vault_bank'/name, out/name)
    shutil.copyfile(ROOT/'third_party'/'creek_surfaces'/'creek_surfaces.png', out/'creek_surfaces.png')
    bark_source = ROOT/'third_party'/'forest_bark'
    for original, baked in (('albedo', 'bark'), ('normal', 'bark_normal'),
                            ('roughness', 'bark_roughness')):
        shutil.copyfile(bark_source/f'{original}.png', out/f'{baked}.png')
    shutil.copyfile(tree_library/'tree-bases.bin', out/'tree-bases.bin')
    for tree in (ROOT / 'assets/trees').glob('vault-tree-*.bin'):
        shutil.copyfile(tree, out / tree.name)
    for name in (tree_maps['bark'], tree_maps['wood'], 'willow.r8', 'wood.r8'):
        shutil.copyfile(ROOT/'third_party'/'buttress'/name, out/name)
    for name in ('leaf_pigment.png', 'leaf_surface.png'):
        shutil.copyfile(ROOT / 'third_party' / 'habitat_foliage' / name, out / name)
    shutil.copyfile(ROOT/'third_party'/'forest_litter'/'albedo.png', out/'duff.png')
    shutil.copyfile(ROOT/'third_party'/'forest_litter'/'creek_litter.ktx', out/'creek_litter.ktx')
    shutil.copyfile(ROOT/'third_party'/'withered_grass'/'albedo.png', out/'meadow.png')
    source = ROOT/'third_party'/'rock_face_03'
    for name, dest in (('albedo', 'rock'), ('normal', 'rock_normal'), ('roughness', 'rock_roughness')):
        shutil.copyfile(source/f'{name}.png', out/f'{dest}.png')
    mesh = Mesh()
    rng = random.Random(seed)
    rx, rz, height = rock['length_m']/2, rock['width_m']/2, rock['height_m']
    # The two secondary terraces are offset, intersecting the main bed. Each
    # reaches its own uneven perimeter, which breaks the overall silhouette.
    ledge(mesh, rng, (-.08*rx, -.07*height, .04*rz), (.83*rx, .86*rz), height, .042)
    ledge(mesh, rng, (.54*rx, -.02*height, -.24*rz), (.50*rx,.60*rz), height*.73, -.065)
    ledge(mesh, rng, (-.48*rx, -.08*height, .39*rz), (.50*rx,.56*rz), height*.51, -.08)
    for _ in range(20):
        a = rng.random()*TAU
        scale = rng.uniform(.034,.13)
        ledge(mesh, rng, (.91*math.cos(a)*rx, -.012, .85*math.sin(a)*rz),
              (rx*scale, rz*scale*rng.uniform(.6,1.4)), height*scale, rng.uniform(-.15,.15))
    surface = RockSurface(mesh)
    hero = SpecimenLeaves(length_steps=80, half_width_steps=6)
    rosette(mesh, surface, random.Random(seed), 0, 0, plant['height_m'], plant['outer_radius_m'],
            plant['blade_pairs'], make_blade=hero.append)
    small = SpecimenLeaves(length_steps=28, half_width_steps=4)
    for fx, fz, scale in ((-.39,.19,.35),(.46,-.18,.28),(-.34,.32,.15),(.51,-.13,.16)):
        rosette(mesh, surface, rng, fx*rx, fz*rz, scale*plant['height_m'],
                scale*plant['outer_radius_m'], max(3, round(plant['blade_pairs']*.65)),
                make_blade=small.append)
    scan_uvs = hero.uvs | small.uvs
    for face in exterior_blades(mesh, scan_uvs):
        (u, v), (u1, v1), (u2, v2) = (mesh.uvs[i] for i in face)
        area = (u1 - u) * (v2 - v) - (u2 - u) * (v1 - v)
        side = 'leaf_rim' if abs(area) < 1e-10 else 'leaf_upper' if area > 0 else 'leaf_lower'
        mesh.faces.setdefault(side, []).append(face)
    del mesh.faces['blade']
    for i, uv in scan_uvs.items():
        # OBJ's third texture coordinate retains attachment-to-tip wind weight.
        mesh.uvs[i] = (*uv, mesh.uvs[i][1])
    shutil.copyfile(SCAN / 'rosette.ktx', out / 'rosette.ktx')
    shutil.copyfile(SCAN / 'rosette.png', out / 'blade.png')
    mesh.save(out/'outcrop.obj', rock['texture_tile_m'])
    shutil.copyfile(SCAN / 'stem.png', out / 'stem.png')
    mats = {
        'rock': {'roughness': .81, 'tip_flex': 0.0, 'normal_map': 'rock_normal.png',
                 'roughness_map': 'rock_roughness.png'},
        'stem': {'roughness': .61, 'tip_flex': .11*plant['tip_flex']},
        'blade': {'roughness': round(.68-.45*plant['wax'],4), 'tip_flex': plant['tip_flex']}
    }
    (out/'materials.json').write_text(json.dumps(mats,indent=2)+'\n')
    with (out/'outcrop.mtl').open('w',encoding='ascii') as f:
        for name, mat in mats.items():
            ns = 2/mat['roughness']**4-2
            f.write(f'newmtl {name}\nKd 1 1 1\nKs 0.04 0.04 0.04\nNs {ns:.1f}\n'
                    f'Pr {mat["roughness"]}\nmap_Kd {name}.png\n')
            if name == 'rock':
                f.write('norm rock_normal.png\nmap_Pr rock_roughness.png\n')
            f.write('\n')
        for name in ('leaf_upper', 'leaf_lower', 'leaf_rim'):
            f.write(f'newmtl {name}\nKd 1 1 1\nmap_Kd blade.png\n\n')
    total = sum(map(len,mesh.faces.values()))
    print(f'{out / "outcrop.obj"}: {len(mesh.positions):,} vertices, {total:,} triangles')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe', type=Path, default=ROOT/'assets'/'outcrop.json')
    parser.add_argument('--out', type=Path, default=ROOT/'build'/'assets')
    args = parser.parse_args()
    generate(json.loads(args.recipe.read_text()), args.out)


if __name__ == '__main__':
    main()
