"""Rosette blade geometry and registered leaf outlines shared by Blender and the coast."""
from collections import Counter
import json
import math
from pathlib import Path

SCAN = Path(__file__).resolve().parents[1] / 'third_party/rosette_leaves'


def blade(mesh, anchor, angle, reach, rise, width, curl, twist, age, phase, torn,
          *, length_steps=28, width_steps=None):
    radial = (math.cos(angle), math.sin(angle))
    lateral = (-radial[1], radial[0])
    # Older fronds split down a rib. The two panels share a central seam
    # at the base, then curl independently as their unsupported tips open.
    sections = ((-1,0),(0,1)) if torn else ((-1,1),)
    split = .56 + .12*math.sin(phase)
    for lo,hi in sections:
        steps = width_steps or (6 if torn else 10)
        flank_sign = lo+hi
        span = [lo+(hi-lo)*k/steps for k in range(steps+1)]
        profile = [(s,1) for s in span] + [(s,-1) for s in reversed(span)]
        profile.append(profile[0])
        rows = []
        for j in range(length_steps + 1):
            t = j/length_steps
            opening = max(0.,(t-split)/(1-split)) if torn else 0.
            width_curve = math.sin(math.pi*t**1.21)
            half_width = width*(.019+.981*max(0.,width_curve)**.72)
            distance = reach*(.58*t + .42*t*t)
            elevation = rise*(1.4*t-.4*t*t)-curl*t**3
            swept = twist*math.sin(math.pi*t*1.15)*t + flank_sign*width*1.32*opening**1.4
            # Torsion rolls the terminal panel to show the reverse surface.
            roll = .47*math.sin(t*2.4+phase)*t + flank_sign*1.15*opening
            distance -= reach*.083*opening**2*(1+.65*math.sin(phase+flank_sign))
            elevation += width*flank_sign*opening*(1+1.7*math.sin(phase+flank_sign))
            row = []
            for s, side in profile:
                flank = abs(s)
                ribs = math.cos(3.5*math.pi*flank+.6*t)
                serration = 1 + flank**4*.063*math.sin(t*math.tau*6+phase)
                offset = half_width*s*serration
                fold = half_width*(.38*flank**1.5+.15*ribs+.12*math.exp(-22*s*s))
                ripple = half_width*.059*flank*math.sin(t*math.tau*4-flank*3+phase)
                thickness = width*(.020*(1-.75*t)+.065*(1-t)**2*math.exp(-16*s*s))
                depth = fold+ripple+side*thickness
                y = anchor[1]+elevation+depth*math.cos(roll)+offset*math.sin(roll)
                across = offset*math.cos(roll)-depth*math.sin(roll)+swept
                row.append(mesh.vertex((anchor[0]+radial[0]*distance+lateral[0]*across,
                                        y,anchor[2]+radial[1]*distance+lateral[1]*across),
                                       ((s+1)/2,t)))
            rows.append(row)
        mesh.grid('blade',[row[::-1] for row in rows])
        for row,bottom in ((rows[0],True),(rows[-1],False)):
            for k in range(steps):
                a,b = row[k],row[k+1]
                c,d = row[2*steps-k],row[2*steps+1-k]
                face = ((a,c,b),(a,d,c))
                mesh.faces['blade'].extend(tuple(reversed(tri)) if bottom else tri for tri in face)


class SpecimenLeaves:
    def __init__(self, length_steps=160, half_width_steps=12):
        self.length_steps = length_steps
        self.half_width_steps = half_width_steps
        self.outlines = json.loads((SCAN / 'outlines.json').read_text())
        self.uvs = {}

    def append(self, mesh, anchor, angle, reach, rise, width, curl, twist, age, phase, torn):
        # Outer leaves carry the exposure damage. A few intact mature leaves
        # break up the progression towards the protected center of the rosette.
        specimen = min(4, int(5 * (1 - age)))
        if age < .66 and math.cos(phase * 2.3) > .77:
            specimen = max(0, specimen - 1)
        profile = self.outlines[specimen]
        start = len(mesh.positions)
        blade(mesh, anchor, angle, reach, rise, width, curl, twist, age, phase, torn,
              length_steps=self.length_steps, width_steps=self.half_width_steps * (1 if torn else 2))

        mirror = -1 if math.sin(phase * 1.7) < 0 else 1
        across_x, across_z = -math.sin(angle), math.cos(angle)
        # Remove the broad scan silhouette to isolate local scallops and bites.
        edges = []
        for row, (left, rib, right, _) in enumerate(profile):
            nearby = profile[max(0, row - 10):row + 11]
            left_mean = sum(p[1] - p[0] for p in nearby) / len(nearby)
            right_mean = sum(p[2] - p[1] for p in nearby) / len(nearby)
            edges.append(((rib - left) / max(left_mean, .001) - 1,
                          (right - rib) / max(right_mean, .001) - 1))
        for i in range(start, len(mesh.positions)):
            u, t = mesh.uvs[i]
            s = 2 * u - 1
            row = round(t * (len(profile) - 1))
            left, rib, right, v = profile[row]
            side = s * mirror
            half = right - rib if side > 0 else rib - left
            self.uvs[i] = (rib + half * side, v)

            # Fit the photographed margin's local deviations to the existing
            # blade. Keep its overall taper, torn tips and points of attachment.
            edge = min(.15, max(-.26, edges[row][int(side > 0)]))
            envelope = math.sin(math.pi * t) ** .75
            offset = width * s ** 5 * edge * envelope
            # A keel holds the middle straight; unsupported margins gather
            # and twist between veins, most visibly along older outer blades.
            keel = -.075 * math.exp(-(s / .09) ** 2)
            crimp = (.045 + .09 * (1 - age)) * abs(s) ** 3 * math.sin(
                31 * t + 2.2 * math.sin(10 * t + phase) + phase + 2 * s)
            x, y, z = mesh.positions[i]
            mesh.positions[i] = (x + across_x * offset, y + width * envelope * (keel + crimp),
                                 z + across_z * offset)


def exterior_blades(source, blade_vertices):
    position_keys = [tuple(round(v, 7) for v in p) for p in source.positions]
    copies = Counter(position_keys[i] for i in blade_vertices)
    def inside_midrib(face):
        return all(source.uvs[i][0] == .5 and copies[position_keys[i]] > 1 for i in face)
    return [f for f in source.faces['blade'] if not inside_midrib(f)]
