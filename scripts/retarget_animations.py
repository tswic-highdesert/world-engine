#!/usr/bin/env python3
"""Bake humanoid glTF/FBX actions onto the canonical mannequin in Blender.

python3 scripts/retarget_animations.py motion.fbx --target mannequin.blend \
    --clip 'walk=mixamo.com' -o walking.blend
"""
import argparse
from bisect import bisect_right
import math
import re
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__" and "bpy" not in sys.modules:
    sys.exit(subprocess.call(["blender", "-b", "--factory-startup", "--python-exit-code", "1",
                              "-P", str(Path(__file__).resolve()), "--", *sys.argv[1:]]))

import bpy
from mathutils import Matrix, Quaternion, Vector

CLIPS = dict(idle="Idle_Loop", walk="Walk_Loop", jog="Jog_Fwd_Loop", sprint="Sprint_Loop",
             crouch_idle="Crouch_Idle_Loop", crouch_walk="Crouch_Fwd_Loop",
             jump_start="Jump_Start", jump_air="Jump_Loop", jump_land="Jump_Land",
             swim_tread="Swim_Idle_Loop", swim_forward="Swim_Fwd_Loop", bike_ride="Driving_Loop",
             turn_left="Idle_Loop", turn_right="Idle_Loop", interact="Interact")
GAITS = {"walk", "jog", "sprint", "crouch_walk"}
GROUNDED = GAITS | {"idle", "crouch_idle", "turn_left", "turn_right", "interact"}
ONE_SHOTS = {"jump_start", "jump_land", "interact"}


def normalized(name):
    return re.sub(r"[^a-z0-9]", "", re.sub(r"^(def-|mixamorig\d*[:_]?)", "",
                                          name.split("|")[-1], flags=re.I).lower())


def map_bones(rig):
    names = {normalized(b.name): b for b in rig.pose.bones}
    quaternius = "DEF-hips" in rig.pose.bones
    aliases = {"hips": ["hips", "pelvis"], "neck": ["neck", "neck1"], "head": ["head"]}
    for i, key in enumerate(("spine", "spine1", "spine2")):
        aliases[key] = ([f"spine00{i+1}"] if quaternius or "spine01" in names else []) + [
            key, f"spine0{i+1}", ("lowerback", "chest", "upperchest")[i]]
    limbs = dict(shoulder=["shoulder", "clavicle"], upper_arm=["upperarm", "arm"],
                 forearm=["forearm", "lowerarm"], hand=["hand", "wrist"],
                 thigh=["thigh", "upleg", "upperleg"], shin=["shin", "leg", "lowerleg", "calf"],
                 foot=["foot", "ankle"], toe=["toe", "toebase", "ball"])
    for side, word in [("l", "left"), ("r", "right")]:
        for bone, variants in limbs.items():
            aliases[bone+"_"+side] = [alias for v in variants for alias in
                                       (v+side, word+v, v+word, side+v)]
    return {key: next((names[n] for n in variants if n in names), None)
            for key, variants in aliases.items()}


def frame_at(frame):
    bpy.context.scene.frame_set(math.floor(frame), subframe=frame % 1)


def bind_action(rig, action):
    anim = rig.animation_data_create()
    anim.use_nla = False
    anim.action = action
    if action and getattr(action, "slots", ()):
        anim.action_slot = next((s for s in action.slots if s.target_id_type == "OBJECT" and
                                 s.name_display == rig.name), action.slots[0])


class Solver:
    def __init__(self, source, target, mapped):
        self.source, self.target, self.mapped = source, target, mapped
        self.bones = sorted(target.data.bones, key=lambda b: len(b.parent_recursive))
        for key in ("hips", "head", "upper_arm_l", "upper_arm_r", "forearm_l", "forearm_r",
                    "thigh_l", "thigh_r", "shin_l", "shin_r", "foot_l", "foot_r"):
            if not mapped[key]:
                raise ValueError(f"Missing source joint for {key} on {source.name}")
        # Build character coordinates from anatomical landmarks (also handles rotated FBX objects).
        self.base = source.matrix_world.copy()
        up = (self.base.to_3x3() @ (mapped["head"].head - mapped["hips"].head)).normalized()
        left = self.base.to_3x3() @ (mapped["thigh_l"].head - mapped["thigh_r"].head)
        # Imported rigs are upright in Blender world. Avoid estimating up from a curved spine.
        if up.z > .9:
            up = Vector((0, 0, 1))
        back = up.cross(left).normalized()
        self.axes = Matrix((back.cross(up).normalized(), back, up)).to_4x4()
        reference = self.axes @ self.base
        self.rest, self.neutral = {}, {}
        for bone in self.bones:
            pb = mapped.get(bone.name)
            if pb is None:
                continue
            self.rest[bone.name] = (reference @ pb.matrix).to_quaternion()
            # Express the destination limb in the source neutral pose before applying
            # the world rotation delta. Bone rolls stay in their respective bind frames.
            swing = Quaternion()
            if bone.name.startswith(("upper_arm_", "forearm_", "hand_", "thigh_", "shin_", "foot_", "toe_")):
                children = [mapped.get(c.name) for c in bone.children if mapped.get(c.name)]
                src_dir = (children[0].head if children else pb.tail) - pb.head
                dst_dir = bone.tail_local - bone.head_local
                swing = dst_dir.rotation_difference(reference.to_3x3() @ src_dir)
            self.neutral[bone.name] = swing @ bone.matrix_local.to_quaternion()
        self.hip = reference @ mapped["hips"].head
        ankle = reference @ mapped["foot_l"].head
        target_hip = target.data.bones["hips"].head_local.z
        target_ankle = target.data.bones["foot_l"].head_local.z
        leg = self.hip.z - ankle.z
        if leg <= 0:
            raise ValueError(f"Invalid reference hip/ankle heights on {source.name}")
        self.floor_z = (self.axes @ self.base.translation).z
        if not 0 <= ankle.z - self.floor_z < .35 * leg:
            # Some FBX exports put the object origin at the pelvis.
            self.floor_z = ankle.z - leg * target_ankle / (target_hip - target_ankle)
        self.scale = target_hip / (self.hip.z - self.floor_z)
        self.source_floor = {}
        for side in ("l", "r"):
            for prefix in ("foot", "toe"):
                name = prefix+"_"+side
                pb = mapped[name]
                if pb:
                    head = reference @ pb.head
                    self.source_floor[name] = (reference @ pb.matrix).inverted() @ Vector((head.x, head.y, self.floor_z))
        # Coarse contact probes at the heel and front of the canonical outsole.
        self.soles = {}
        for side in ("l", "r"):
            for prefix, y in (("foot", .09), ("toe", -.186)):
                b = target.data.bones[prefix+"_"+side]
                p = Vector((b.head_local.x, y, 0))
                self.soles[b.name] = p - b.head_local

    def fit_crouch(self, source_world, heads, desired, rotations, soles):
        # Different femur/tibia proportions matter most in deep flexion. Preserve
        # source sole clearance and the retargeted horizontal arc of each foot.
        dy = {}
        for side in ("l", "r"):
            keys = ["foot_"+side, "toe_"+side]
            source_z = min((source_world @ self.mapped[k].matrix @ self.source_floor[k]).z
                           for k in keys if k in self.source_floor)
            lift = max(0., source_z - self.floor_z) * self.scale
            dy[side] = lift - min(soles[k].z for k in keys)
        pelvis = min(dy.values())
        for side, shift in dy.items():
            foot, toe = "foot_"+side, "toe_"+side
            soles[foot].z += shift
            soles[toe].z += shift
            rise = shift - pelvis
            if rise < 1e-6:
                continue
            thigh, shin = "thigh_"+side, "shin_"+side
            hip, knee, ankle = heads[thigh], heads[shin], heads[foot]
            upper, lower = knee-hip, ankle-knee
            goal = ankle + Vector((0, 0, rise))
            axis = (goal-hip).normalized()
            distance = min((goal-hip).length, upper.length + lower.length)
            along = (distance**2 + upper.length_squared - lower.length_squared) / (2*distance)
            pole = (upper - axis * upper.dot(axis)).normalized()
            bend = hip + axis * along + pole * math.sqrt(max(0., upper.length_squared - along**2))
            desired[thigh] = upper.rotation_difference(bend-hip) @ desired[thigh]
            desired[shin] = lower.rotation_difference(goal-bend) @ desired[shin]
            # The ankle keeps its sampled rotation, including source heel/toe roll.
            for key in (thigh, shin, foot):
                b = self.target.data.bones[key]
                parent_delta = desired[b.parent.name] @ b.parent.matrix_local.to_quaternion().inverted()
                rotations[key] = (parent_delta @ b.matrix_local.to_quaternion()).inverted() @ desired[key]
        return pelvis

    def sample(self, name, phase):
        source_world = self.axes @ self.source.matrix_world
        offset = ((source_world @ self.mapped["hips"].head) - self.hip) * self.scale
        offset.y = 0
        if name == "bike_ride":
            # Raise the driving seat to the Survey Bike saddle datum (.61 m).
            offset.z += .19
        turn = 1 if name == "turn_left" else -1 if name == "turn_right" else 0
        step = math.sin(phase * math.tau) if turn else 0
        offset.x += turn * .033 * step
        rotations, desired, heads = {}, {}, {}
        for b in self.bones:
            key = b.name
            rest = b.matrix_local.to_quaternion()
            parent_delta = Quaternion()
            if b.parent:
                p = b.parent
                parent_delta = desired[p.name] @ p.matrix_local.to_quaternion().inverted()
                heads[key] = heads[p.name] + parent_delta @ (b.head_local - p.head_local)
            else:
                heads[key] = b.head_local + offset
            pb = self.mapped.get(key)
            world = parent_delta @ rest
            if pb:
                delta = (source_world @ pb.matrix).to_quaternion() @ self.rest[key].inverted()
                world = delta @ self.neutral[key]
            if name == "bike_ride" and key != "hips" and not key.startswith(("thigh", "shin", "foot", "toe")):
                world = Quaternion((1, 0, 0), math.radians(18)) @ world
            if turn:
                sign = 1 if key.endswith("_l") else -1
                lift = max(0., sign * step)
                if key.startswith(("thigh_", "shin_")):
                    angle = (-.15 if key.startswith("thigh") else .20) * lift
                    world = Quaternion((1, 0, 0), angle) @ world
                yaw = (.13 if key == "hips" or key.startswith("thigh_") else -.08)
                world = Quaternion((0, 0, 1), turn * yaw * step) @ world
            desired[key] = world
            rotations[key] = (parent_delta @ rest).inverted() @ world
        soles = {}
        if name in GROUNDED:
            for key, point in self.soles.items():
                skin = desired[key] @ self.target.data.bones[key].matrix_local.to_quaternion().inverted()
                soles[key] = heads[key] + skin @ point
            floor = min(point.z for point in soles.values())
            flight = 0.
            if name in {"jog", "sprint"}:
                src_floor = min((source_world @ self.mapped[k].matrix @ pt).z
                                for k, pt in self.source_floor.items())
                flight = max(0., (src_floor - self.floor_z) * self.scale)
            if name.startswith("crouch_"):
                offset.z += self.fit_crouch(source_world, heads, desired, rotations, soles)
            else:
                offset.z += flight - floor
                for point in soles.values():
                    point.z += flight - floor
            for side in ("l", "r"):
                soles["ankle_"+side] = heads["foot_"+side]
        return rotations, offset, soles


def gait_timeline(samples, name):
    """Recover distance along the ground from the rolling heel/toe contact."""
    n = len(samples)
    points = [s[2] for s in samples]
    def strike(side):
        heel, toe = "foot_"+side, "toe_"+side
        low = [min(p[heel].z, p[toe].z) < .018 for p in points]
        crossings = [i for i in range(n) if low[i] and not low[i-1]]
        if not crossings:
            raise ValueError(f"No distinct {side} touchdown in {name}")
        return min(crossings, key=lambda i: points[i][heel].y)

    right, left = strike("r"), strike("l")
    distances, ground_travel = [], []
    for side, start, stop in (("r", right, left), ("l", left, right)):
        # One full cycle covers two backward sweeps of the ankle. Measure each
        # side independently to retain small asymmetries in the source.
        centers = [p["ankle_"+side].y for p in points]
        sweep = max(centers) - min(centers)
        travel = []
        for i in range(start, start+(stop-start)%n):
            a, b = points[i%n], points[(i+1)%n]
            # Use displacement of the same material point across each interval.
            # Comparing the heel at strike to the toe at lift-off loses the foot length.
            key = min(("foot_"+side, "toe_"+side), key=lambda k: a[k].z + b[k].z)
            dy = b[key].y - a[key].y
            travel.append(dy if min(a[key].z, b[key].z) < .023 else None)
        stance = [d for d in travel if d is not None and d > 0]
        if not stance:
            raise ValueError(f"No backward stance travel in {name}")
        airborne = travel.count(None)
        # Fit the airborne intervals into the remaining step distance. During
        # stance, a metre of backward contact travel consumes a metre of phase.
        # Reserve sampling time for the flight arc even when the heel-to-toe
        # roll consumes nearly the entire ankle sweep. Otherwise a bent leg
        # can traverse the airborne portion between consecutive cooked keys.
        flight_step = max(sweep / (3 * len(travel)), (sweep - sum(stance)) / max(1, airborne))
        cumulative, support = [0.], [0.]
        for d in travel:
            cumulative.append(cumulative[-1] + (d if d is not None and d > 0 else flight_step))
            support.append(support[-1] + (d if d is not None else flight_step))
        distances.append(cumulative)
        ground_travel.append(support)
    stride = sum(d[-1] for d in ground_travel)
    if stride <= 0:
        raise ValueError(f"No forward ground travel in {name}")
    print(f"GAIT {name}: stride={stride:.4f} m, right/left strike at "
          f"{right/n:.3f}/{left/n:.3f} of source cycle", flush=True)

    def source_phase(phase):
        half = int(phase >= .5)
        d = distances[half]
        at = (2*phase - half) * d[-1]
        i = min(len(d)-2, bisect_right(d, at)-1)
        alpha = (at-d[i]) / (d[i+1]-d[i])
        source_frame = ((left if half else right) + i + alpha) % n
        support = ground_travel[half]
        travel = (ground_travel[0][-1] if half else 0.) + support[i] + alpha * (support[i+1]-support[i])
        # A periodic pelvis shift accounts for unequal step lengths and the heel
        # rolling onto the toe. It closes exactly at the seam; root drift stays zero.
        return source_frame, stride * phase - travel

    return source_phase


def bake(source, target, solver, name, action):
    bind_action(source, action)
    start, end = action.frame_range
    count = max(2, round(end-start))
    cyclic = name in CLIPS and name not in ONE_SHOTS or action.name.lower().endswith("_loop")
    if name in GAITS:
        count += count % 2
    resolution = count * (4 if name in GAITS else 1)
    samples = []
    for i in range(resolution + (not cyclic)):
        frame_at(start + (end-start) * i/resolution)
        samples.append(solver.sample(name, i/resolution))
    source_phase = gait_timeline(samples, name) if name in GAITS else lambda phase: (phase * resolution, 0.)

    old = bpy.data.actions.get(name)
    if old:
        bpy.data.actions.remove(old)
    result = bpy.data.actions.new(name)
    result.use_fake_user = True
    bind_action(target, result)
    previous = {}
    hip = target.pose.bones["hips"]
    for i in range(count+1):
        t, hip_shift = source_phase(0. if cyclic and i == count else i/count)
        j = math.floor(t)
        a, b = samples[j % len(samples)], samples[(j+1) % len(samples)]
        frame = i  # Integer keys preserve both endpoints in Blender's sampled glTF export.
        for pb in target.pose.bones:
            q = a[0][pb.name].slerp(b[0][pb.name], t-j)
            if pb.name in previous:
                q.make_compatible(previous[pb.name])
            previous[pb.name] = q
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = q
            pb.keyframe_insert(data_path="rotation_quaternion", frame=frame, group=pb.name)
        location = a[1].lerp(b[1], t-j)
        location.y += hip_shift
        hip.location = hip.bone.matrix_local.to_quaternion().inverted() @ location
        hip.keyframe_insert(data_path="location", frame=frame, group="hips")
    bind_action(target, None)


def retarget(path, target, clips=None):
    before, actions = set(bpy.data.objects), set(bpy.data.actions)
    if path.suffix.lower() == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path), ignore_leaf_bones=False)
    else:
        bpy.ops.import_scene.gltf(filepath=str(path))
    imported = set(bpy.data.objects) - before
    source, = [o for o in imported if o.type == "ARMATURE"]
    source_actions = {a.name: a for a in set(bpy.data.actions) - actions}
    if not source_actions:
        raise ValueError(f"No animations in {path}")
    bind_action(source, source_actions.get("A_TPose"))
    for pb in source.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    frame_at(0)
    solver = Solver(source, target, map_bones(source))
    if clips is None:
        clips = CLIPS if "Walk_Loop" in source_actions else {a: a for a in source_actions}
    # Imported names can match existing target actions. Keep their identities independent.
    for action in source_actions.values():
        action.name = "__source__" + action.name
    for name, src in clips.items():
        action = source_actions.get(src)
        if not action:
            matches = [a for key, a in source_actions.items()
                       if re.sub(r"\.\d{3}$", "", key.split("|")[-1]) == src]
            if len(matches) != 1:
                raise ValueError(f"Missing or ambiguous {src!r}. Available: {list(source_actions)}")
            action = matches[0]
        bake(source, target, solver, name, action)
    for o in imported:
        bpy.data.objects.remove(o, do_unlink=True)
    for a in source_actions.values():
        bpy.data.actions.remove(a)
    bind_action(target, None)
    for pb in target.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    bpy.data.orphans_purge(do_recursive=True)
    frame_at(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--target", required=True, type=Path, help="Canonical target .blend")
    p.add_argument("-o", "--output", required=True, type=Path)
    p.add_argument("--clip", action="append", metavar="TARGET=SOURCE")
    args = p.parse_args(sys.argv[sys.argv.index("--")+1:])
    source, target, output = (path.resolve() for path in (args.source, args.target, args.output))
    bpy.ops.wm.open_mainfile(filepath=str(target))
    rig, = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    retarget(source, rig, dict(v.split("=", 1) for v in args.clip) if args.clip else None)
    if output.suffix.lower() == ".glb":
        bpy.ops.export_scene.gltf(filepath=str(output), export_animation_mode="ACTIONS",
                                  export_anim_single_armature=True)
    else:
        bpy.ops.wm.save_as_mainfile(filepath=str(output), compress=True)


if __name__ == "__main__":
    main()
