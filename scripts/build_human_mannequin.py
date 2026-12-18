#!/usr/bin/env python3
"""Generate the 1.78 m survey mannequin, export its interchangeable rig and cook it.

Run python3 scripts/build_human_mannequin.py from any directory.
Authored coordinates below use lateral X (left), height and forward distance.
"""
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "assets/characters/human-mannequin"
COOKED = ROOT / "out/cooked/human-mannequin.pbrbin"

if __name__ == "__main__" and "bpy" not in sys.modules:
    subprocess.run(["blender", "-b", "--factory-startup", "--python-exit-code", "1",
                    "-P", str(Path(__file__).resolve())], check=True)
    sys.exit(0)

import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 30
verts, faces, materials, assignments, vertex_weights = [], [], [], [], []


def point(x, height, forward):
    return (x, -forward, height)


def material(name, color, rough=0.79, metallic=0.0):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    if mat.node_tree is None:
        mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Roughness"].default_value = rough
    shader.inputs["Metallic"].default_value = metallic
    materials.append(mat)
    return len(materials) - 1


canvas = material("Petrol | field canvas", (.065, .157, .155))
yoke = material("Deep fjord | storm yoke", (.038, .083, .087))
ochre = material("Saffron | survey tape", (.84, .39, .075))
pants = material("Slate | twill", (.095, .115, .127))
knees = material("Graphite | reinforced panels", (.05, .067, .072))
leather = material("Oiled umber | boots", (.11, .065, .043), .59)
rubber = material("Basalt | outsole", (.026, .031, .032))
gloves = material("Tobacco | work gloves", (.23, .132, .068))
web = material("Webbing | utility belt", (.068, .076, .057))
metal = material("Antique brass | hardware", (.48, .31, .14), .44, .56)
skin = material("Warm clay | skin", (.59, .32, .208), .62)
lip = material("Muted rose | lips", (.39, .158, .116), .7)
hair = material("Dark umber | cropped hair", (.054, .031, .023))
sclera = material("Ivory | sclera", (.64, .53, .43), .43)
eye = material("Dark hazel | eyes", (.092, .067, .045), .36)


def graded(stops):
    """Crossfade adjacent rings across flexion zones."""
    def sample(x, h, f):
        if h <= stops[0][0]:
            return {stops[0][1]: 1.0}
        for (lo, a), (hi, b) in zip(stops, stops[1:]):
            if h <= hi:
                if a == b:
                    return {a: 1.0}
                t = (h - lo) / (hi - lo)
                t = t * t * (3 - 2 * t)
                return {a: 1 - t, b: t}
        return {stops[-1][1]: 1.0}
    return sample


def loft(rows, mat, bones, n=24, squareness=1.0, sculpt=None):
    """Closed tailored cross-sections. Rows ascend from sole/hem to crown."""
    first = len(verts)
    for h, cx, cf, rx, rf in rows:
        for j in range(n):
            a = math.tau * j / n
            sx, sf = math.sin(a), math.cos(a)
            x = cx + rx * math.copysign(abs(sx) ** squareness, sx)
            f = cf + rf * math.copysign(abs(sf) ** squareness, sf)
            z = h
            if sculpt:
                x, z, f = sculpt(x, h, f, sx, sf)
            verts.append(point(x, z, f))
            vertex_weights.append({bones: 1.0} if isinstance(bones, str) else bones(x, z, f))
    def face(indices):
        faces.append(indices)
        assignments.append(mat)
    for r in range(len(rows) - 1):
        for j in range(n):
            i = first + r * n
            k = (j + 1) % n
            face((i+j, i+k, i+n+k, i+n+j))
    face(tuple(first + j for j in reversed(range(n))))
    last = first + (len(rows) - 1) * n
    face(tuple(last + j for j in range(n)))


def pad(cx, h, f, rx, rh, rf, mat, bone, square=.52):
    # Flap, fastener or shaped pad with bevels around both faces.
    loft([(h+rh*z, cx, f, rx*r, rf*r) for z, r in
          [(-1, .72), (-.8, .96), (-.57, 1), (.65, 1), (.9, .92), (1, .7)]],
         mat, bone, 16, square)


def centered(rows, mat, bone, n=32, square=.87, sculpt=None):
    loft([(h, 0, f, x, depth) for h, x, depth, f in rows], mat, bone, n, square, sculpt)


torso = graded([(.91, "hips"), (1.04, "spine"), (1.17, "spine1"), (1.33, "spine2")])
centered([(.805,.127,.075,-.004),(.855,.153,.095,-.009),(.93,.158,.108,-.015),
          (1.03,.143,.095,-.006)], pants, "hips")
centered([(.905,.166,.108,-.003),(.918,.17,.11,-.003),(.956,.167,.114,-.003),
          (1.02,.148,.104,0),(1.08,.15,.102,-.002),(1.15,.162,.108,0),
          (1.23,.184,.117,.002),(1.31,.201,.12,.006),(1.375,.207,.109,.001),
          (1.415,.192,.096,-.005),(1.445,.125,.08,-.004),(1.475,.072,.061,0)], canvas, torso)
# Raglan shoulder yoke, stand collar and contrasting throat insert.
centered([(1.36,.208,.112,.001),(1.379,.21,.111,.001),(1.416,.196,.099,-.005),
          (1.446,.128,.083,-.004),(1.478,.072,.062,0)], yoke, "spine2")
centered([(1.453,.079,.07,0),(1.464,.083,.073,0),(1.514,.072,.06,-.004),
          (1.52,.067,.057,-.004)], canvas, "spine2")
loft([(h,0,f,.006,.0035) for h,f in [
    (1.02,.107),(1.08,.102),(1.15,.11),(1.23,.12),(1.31,.128),
    (1.36,.12),(1.38,.116),(1.416,.096),(1.444,.081),(1.463,.069),
    (1.48,.068),(1.505,.06)]], yoke, torso, 12, .55)
pad(0,1.385,.116,.004,.012,.004,metal,"spine2")
for side in [-1,1]:
    x = .103 * side
    pad(x,1.282,.111,.049,.045,.011,canvas,"spine2")
    pad(x,1.313,.12,.05,.014,.008,yoke,"spine2")
    pad(x,1.312,.128,.005,.004,.002,metal,"spine2")
pad(-.103,1.348,.111,.037,.006,.003,ochre,"spine2")
centered([(.973,.159,.11,-.001),(.977,.164,.115,-.001),(1.017,.152,.109,0),
          (1.021,.147,.103,0)],web,"hips")
pad(0,.997,.114,.031,.02,.009,metal,"hips")
pad(0,.997,.124,.019,.011,.003,web,"hips")
for side in [-1,1]:
    pad(side*.145,.975,.058,.029,.041,.036,leather,"hips")
    pad(side*.145,.999,.079,.03,.011,.019,web,"hips")

# Neck and asymmetric planes of the face. A projected brow, cheekbones and
# tapered mandible give the head a readable profile even at world distance.
centered([(1.46,.056,.055,-.005),(1.5,.058,.056,0),(1.555,.053,.052,.007),
          (1.598,.058,.06,.009)],skin,"neck")
def face_planes(x,h,f,sx,sf):
    if sf > 0:
        cheek = .009*math.exp(-((abs(x)-.047)/.021)**2-((h-1.633)/.021)**2)
        socket = .009*math.exp(-((abs(x)-.033)/.019)**2-((h-1.661)/.012)**2)
        f += sf*(cheek-socket)
    return x,h,f

centered([(1.546,.028,.03,.042),(1.557,.044,.05,.036),(1.578,.062,.069,.019),
          (1.601,.072,.083,.009),(1.629,.079,.089,.003),(1.649,.079,.091,.002),
          (1.662,.079,.09,0),(1.676,.08,.094,0),(1.699,.082,.094,-.004),
          (1.73,.08,.09,-.006),(1.752,.069,.077,-.009),(1.768,.042,.051,-.009)],
         skin,"head",48,.89,face_planes)
centered([(1.625,.012,.008,.098),(1.632,.018,.014,.099),(1.641,.013,.014,.099),
          (1.667,.009,.009,.093),(1.678,.009,.005,.091)],skin,"head",20)
def facial_strip(rows, mat):
    """Elliptical sections swept laterally along the socket or lip."""
    first = len(verts)
    for x, h, f, height, depth in rows:
        for i in range(12):
            a = math.tau*i/12
            verts.append(point(x,h+height*math.sin(a),f+depth*math.cos(a)))
            vertex_weights.append({"head":1})
    for k in range(len(rows)-1):
        for i in range(12):
            a = first+12*k
            j = (i+1)%12
            faces.append((a+i,a+12+i,a+12+j,a+j))
            assignments.append(mat)
    # Tiny tapered ends close inside the face.

facial_strip([(-.026,1.600,.086,.0005,.001),(-.016,1.599,.092,.002,.002),
              (-.006,1.602,.096,.002,.002),(0,1.601,.097,.002,.002),
              (.006,1.602,.096,.002,.002),(.016,1.599,.092,.002,.002),
              (.026,1.600,.086,.0005,.001)],lip)
facial_strip([(-.022,1.598,.09,.0005,.001),(0,1.596,.095,.0024,.0026),
              (.022,1.598,.09,.0005,.001)],skin)
for s in [-1,1]:
    pad(s*.077,1.638,-.013,.014,.024,.017,skin,"head",.95)
    def feature(rows, mat):
        facial_strip(sorted((s*x,h,f,r,d) for x,h,f,r,d in rows), mat)
    feature([(.016,1.659,.087,.0006,.001),(.023,1.660,.086,.0034,.0025),
             (.032,1.661,.084,.0045,.0032),(.042,1.662,.081,.0034,.002),
             (.05,1.663,.075,.0006,.001)],sclera)
    feature([(.027,1.661,.0875,.0009,.0008),(.03,1.661,.0876,.0041,.001),
             (.034,1.661,.087,.0041,.001),(.037,1.661,.0863,.0008,.0008)],eye)
    feature([(.016,1.66,.088,.0006,.001),(.026,1.664,.088,.0013,.0016),
             (.034,1.665,.086,.0014,.0017),(.043,1.665,.081,.001,.0014),
             (.051,1.663,.075,.0005,.001)],lip)
    feature([(.014,1.672,.092,.0006,.001),(.019,1.674,.093,.0027,.002),
             (.03,1.677,.09,.0031,.002),(.042,1.678,.085,.0025,.002),
             (.054,1.674,.077,.0007,.001)],hair)

def hairline(x,h,f,sx,sf):
    # Nape drops behind the ears, front fringe climbs toward the left temple.
    amount = max(0, (1.752-h)/.05)
    temple = .022 * math.exp(-((abs(sx)-.985)/.04)**2)
    return x, h - amount*(.088*(1-sf)/2 + .007*sx + temple), f
centered([(1.704,.082,.095,-.006),(1.713,.085,.098,-.007),(1.741,.082,.093,-.009),
          (1.759,.072,.084,-.009),(1.773,.05,.061,-.006),(1.78,.016,.023,-.01)],
         hair,"head",40,.93,hairline)

# Closed, continuous sleeve and trouser panels carry interpolated joint weights.
for s, suffix in [(1,"_l"),(-1,"_r")]:
    thigh, shin, foot, toe = [n+suffix for n in ("thigh","shin","foot","toe")]
    upper, fore, hand = [n+suffix for n in ("upper_arm","forearm","hand")]
    leg = graded([(.36,shin),(.425,shin),(.50,thigh),(.83,thigh),(.95,"hips")])
    def side_loft(rows, mat, bone, n=24, square=.9):
        loft([(h,s*x,f,rx,rf) for h,x,f,rx,rf in rows],mat,bone,n,square)
    side_loft([(.145,.113,-.003,.052,.054),(.19,.112,-.004,.06,.062),
               (.25,.11,-.009,.056,.061),(.32,.108,-.016,.068,.077),
               (.38,.105,-.003,.062,.067),(.438,.105,.013,.061,.064),
               (.465,.103,.016,.068,.071),(.51,.101,.007,.069,.076),
               (.595,.098,.001,.082,.088),(.735,.092,-.002,.094,.102),
               (.84,.083,-.004,.091,.1),(.925,.079,-.004,.078,.092)], pants,leg)
    # Convex cap follows the patella instead of cutting through it at mid-flexion.
    side_loft([(.397,.105,.049,.031,.024),(.414,.105,.055,.047,.024),
               (.45,.104,.058,.052,.029),(.479,.103,.06,.051,.028),
               (.501,.102,.055,.039,.026)],knees,leg,24,.81)
    pad(s*.155,.719,.043,.036,.06,.039,knees,thigh)
    pad(s*.156,.757,.059,.037,.013,.033,pants,thigh)
    def boot_weights(x,h,f):
        t = min(1,max(0,(f-.075)/.065))
        return {foot:1-t, toe:t}
    side_loft([(0,.113,.048,.064,.138),(.009,.113,.048,.069,.14),
               (.022,.113,.049,.069,.142),(.031,.113,.05,.067,.14)],rubber,boot_weights,32,.55)
    side_loft([(.022,.113,.05,.066,.14),(.04,.113,.048,.067,.139),
               (.065,.113,.042,.064,.131),(.083,.113,.025,.06,.11),
               (.112,.113,.004,.053,.082),(.151,.113,-.004,.054,.065),
               (.189,.113,-.004,.056,.063),(.2,.113,-.004,.053,.06)],leather,boot_weights,32,.7)
    side_loft([(.171,.113,-.004,.057,.066),(.186,.113,-.004,.058,.066),
               (.197,.113,-.004,.055,.063)],rubber,foot)
    for h,f in [(.09,.105),(.111,.084),(.131,.069),(.15,.06)]:
        pad(s*.113,h,f,.034,.003,.005,web,foot)
    arm = graded([(.853,fore),(1.075,fore),(1.16,upper),(1.345,upper),(1.426,"shoulder"+suffix)])
    side_loft([(.867,.292,.049,.039,.037),(.893,.29,.046,.045,.042),
               (.943,.283,.032,.048,.046),(1.012,.276,.013,.054,.053),
               (1.081,.268,-.001,.051,.05),(1.124,.265,-.006,.049,.05),
               (1.179,.251,-.006,.059,.064),(1.265,.236,-.003,.067,.07),
               (1.337,.215,-.002,.073,.075),(1.385,.205,-.003,.065,.07),
               (1.413,.194,-.008,.049,.051),(1.424,.188,-.008,.029,.034)],canvas,arm)
    side_loft([(1.296,.23,-.003,.071,.073),(1.316,.224,-.003,.073,.075),
               (1.336,.216,-.002,.074,.076)],yoke,arm)
    side_loft([(1.302,.228,-.003,.073,.075),(1.311,.225,-.003,.075,.077)],ochre,arm)
    side_loft([(.862,.293,.05,.04,.038),(.869,.293,.05,.044,.042),
               (.903,.289,.043,.047,.045)],yoke,fore)
    side_loft([(.762,.302,.059,.026,.031),(.776,.302,.06,.033,.04),
               (.813,.3,.06,.036,.046),(.844,.296,.054,.034,.042),
               (.88,.292,.049,.032,.031)],gloves,hand)
    for finger in range(4):
        f = .035+finger*.015
        h = .741 + .005*abs(finger-1)
        pad(s*.3,h+.018,f,.023,.027,.008,gloves,hand,.87)
    pad(s*.272,.812,.089,.015,.033,.019,gloves,hand,.9)

mesh = bpy.data.meshes.new("Survey field uniform")
mesh.from_pydata(verts, [], faces)
mesh.update()
body = bpy.data.objects.new("Surveyor", mesh)
scene.collection.objects.link(body)
for m in materials:
    mesh.materials.append(m)
for poly, mat in zip(mesh.polygons, assignments):
    poly.material_index = mat
    poly.use_smooth = True

rig_data = bpy.data.armatures.new("Human 22")
rig = bpy.data.objects.new("Human", rig_data)
scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
rig.select_set(True)
bpy.ops.object.mode_set(mode="EDIT")


def joint(name, start, end, parent=None):
    b = rig_data.edit_bones.new(name)
    b.head, b.tail = point(*start), point(*end)
    if parent:
        b.parent = rig_data.edit_bones[parent]


core = [(0,.91,0),(0,1.025,0),(0,1.15,0),(0,1.285,0),(0,1.47,0),
        (0,1.557,.009),(0,1.78,0)]
names = ["hips","spine","spine1","spine2","neck","head"]
for i, name in enumerate(names):
    joint(name,core[i],core[i+1],names[i-1] if i else None)
for s, suffix in [(1,"_l"),(-1,"_r")]:
    for chain, pts, parent in [
        (["shoulder","upper_arm","forearm","hand"],
         [(.034,1.406,0),(.199,1.38,0),(.265,1.116,-.007),(.293,.874,.048),(.302,.747,.062)],"spine2"),
        (["thigh","shin","foot","toe"],
         [(.08,.918,0),(.103,.452,.016),(.113,.103,-.004),(.113,.041,.111),(.113,.033,.185)],"hips")]:
        for i,name in enumerate(chain):
            name += suffix
            start,end = pts[i:i+2]
            joint(name,(s*start[0],*start[1:]),(s*end[0],*end[1:]),parent)
            parent = name
bpy.ops.object.mode_set(mode="OBJECT")
body.parent = rig
mod = body.modifiers.new("Articulation","ARMATURE")
mod.object = rig
groups = {b.name: body.vertex_groups.new(name=b.name) for b in rig_data.bones}
for i, weights in enumerate(vertex_weights):
    for name, weight in weights.items():
        if weight > 0:
            groups[name].add([i], weight, "REPLACE")

sys.path.insert(0, str(ROOT / "scripts"))
from retarget_animations import CLIPS, retarget

library = ROOT / "third_party/quaternius_ual/AnimationLibrary_Godot_Standard.gltf"
if library.is_file() and library.with_suffix(".bin").is_file():
    retarget(library, rig)
elif ASSET.with_suffix(".blend").is_file():
    # Keep the previous bake usable in checkouts without the source library.
    with bpy.data.libraries.load(str(ASSET.with_suffix(".blend"))) as (src, dst):
        dst.actions = [name for name in src.actions if name in CLIPS]
    for action in dst.actions:
        action.use_fake_user = True
    print(f"Universal Animation Library missing. Reused {len(dst.actions)} baked actions.", flush=True)
else:
    print("Universal Animation Library missing. Exporting the mannequin in its rest pose.", flush=True)

scene.frame_set(1)
ASSET.parent.mkdir(parents=True, exist_ok=True)
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(ASSET.with_suffix(".blend")), compress=True)
bpy.ops.export_scene.gltf(filepath=str(ASSET.with_suffix(".glb")), export_format="GLB",
                          export_animation_mode="ACTIONS", export_anim_single_armature=True,
                          export_force_sampling=True, export_rest_position_armature=True)

# Both the command-line wrapper and direct headless Blender invocation produce
# exactly the same source exports and runtime package.
from cook_glb import parse_args, run_cook

run_cook(parse_args([str(ASSET.with_suffix(".blend")), "-o", str(COOKED),
                     "--lods", "0,7500,3000", "--no-ground-align"]))
