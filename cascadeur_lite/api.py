"""Agent API: every function takes plain values and returns JSON-safe
dicts, so an agent can call it through an MCP "run Python in Blender"
tool (Blender's own MCP or blender-mcp) or a headless script:

    import cascadeur_lite.api as cl
    result = cl.describe()                         # what is in the scene
    result = cl.export_json(keys="auto", n_keys=8, path="/tmp/thrust.json")
    result = cl.import_json("/tmp/thrust.json", frames="all")
    result = cl.analyze()                          # contacts, flights, balance
    result = cl.fix()                              # physics clean-up
    result = cl.hit_reaction("/tmp/thrust.json", victim="Gall", gain=2)
    result = cl.import_kimodo_glb("/path/run/run.glb")  # Kimodo moves / AssetFurnace take

The math on the JSON itself (resample, hit-stop, retime, pose templates)
needs no Blender: cascadeur_lite/core/animjson.py, also as a CLI:
    python -m core.animjson resample clip.json --keys 8 -o out.json
(run from the cascadeur_lite folder).
"""
import math
import os

import bpy

from . import animio, kexport, mapping, solver
from .core import animjson as aj
from .core import contacts as ccontacts
from .core import impact


HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.join(HERE, "examples")
BUNDLED_POSES = os.path.join(EXAMPLES, "poses_legionary.json")


def _armature(name=None):
    if name:
        ob = bpy.data.objects.get(name)
        if ob is None or ob.type != "ARMATURE":
            raise ValueError(f"no armature named {name!r}")
        return ob
    ob = bpy.context.view_layer.objects.active
    if ob is not None and ob.type == "ARMATURE":
        return ob
    arms = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    if len(arms) == 1:
        return arms[0]
    raise ValueError("several armatures: pass armature=<name> (" +
                     ", ".join(o.name for o in arms) + ")")


def import_kimodo_glb(path, contacts=True, fps=None):
    """Import a take from Kimodo moves (AssetFurnace add-on): <run>.glb with the SOMA77
    skeleton, Y up, metres, 30 fps. Foot contacts come from <run>.npz next to it when it
    has them; a packed AssetFurnace NPZ has none, then Analyze finds them from the motion.
    Sets the scene to the clip's fps and frame range first, so frames are not resampled."""
    import json
    import os
    from .core import kimodo
    if not os.path.isfile(path):
        raise ValueError(f"no file {path}")
    folder = os.path.dirname(path)
    if fps is None:
        fps = 30.0
        mj = os.path.join(folder, "move.json")
        if os.path.isfile(mj):
            try:
                fps = float(json.load(open(mj, encoding="utf8")).get("fps", fps))
            except (ValueError, OSError):
                pass
    sc = bpy.context.scene
    sc.render.fps, sc.render.fps_base = int(round(fps)), 1.0
    before = set(bpy.data.objects)
    # bones must end exactly at their child (knee, ankle...) for the IK rig: "FORTUNE".
    # Blender's default points every bone along +Y of its node (straight up here, gaps of
    # 40-85 cm); "TEMPERANCE" snaps to an axis and leaves 3.5 cm at the ankle. The motion is
    # the same with all three (checked to 0.0 cm).
    try:
        bpy.ops.import_scene.gltf(filepath=path, bone_heuristic="FORTUNE")
    except TypeError:
        bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    arms = [o for o in new if o.type == "ARMATURE"]
    if not arms:
        raise ValueError("this GLB has no armature")
    arm = arms[0]
    for o in bpy.context.view_layer.objects:
        o.select_set(o == arm)
    bpy.context.view_layer.objects.active = arm
    act = arm.animation_data.action if arm.animation_data else None
    first = sc.frame_start
    if act is not None:
        a, b = act.frame_range
        first = int(round(a))
        sc.frame_start, sc.frame_end = first, int(round(b))
        sc.frame_set(first)
    names = [b.name for b in arm.data.bones]
    if act is not None:
        # the knee/elbow hinge axes, from the clip itself (kept on the armature)
        solver.learn_hinges(bpy.context, arm, mapping.get_map(arm, bpy.data.texts))
        sc.frame_set(first)
    out = {"armature": arm.name, "objects": [o.name for o in new], "fps": fps,
           "frame_range": [sc.frame_start, sc.frame_end], "scheme": mapping.detect_scheme(names),
           "bones": len(names), "contacts": None, "warnings": []}
    if out["scheme"] != "soma":
        out["warnings"].append("not a SOMA skeleton; bones will be guessed by name")
    npz = os.path.splitext(path)[0] + ".npz"
    if contacts and os.path.isfile(npz):
        info = {}
        feet = kimodo.load_npz(npz, info=info)
        out["npz_kind"] = info.get("kind")
        if info.get("warning"):
            out["warnings"].append(info["warning"])
        if feet is not None:
            solver.write_hints(arm, first, feet, os.path.basename(npz))
            out["contacts"] = {k: len(ccontacts.intervals(v)) for k, v in feet.items()}
    return out


def _map(arm):
    return mapping.get_map(arm, bpy.data.texts)


def describe(armature=None):
    """Scene and rig facts an agent needs before writing JSON."""
    sc = bpy.context.scene
    arms = [o.name for o in sc.objects if o.type == "ARMATURE"]
    out = {"armatures": arms, "frame_range": [sc.frame_start, sc.frame_end],
           "fps": sc.render.fps / sc.render.fps_base, "frame_current": sc.frame_current,
           "format": aj.FORMAT, "version": aj.VERSION, "points": list(aj.POINTS),
           "poles": list(aj.POLES)}
    if not arms:
        return out
    arm = _armature(armature)
    m = _map(arm)
    out.update({"armature": arm.name, "scheme": mapping.detect_scheme(
        [b.name for b in arm.data.bones]), "roles": m,
        "missing": mapping.missing_for_solver(m), "leg_length": animio.leg_length(arm, m),
        "current_pose": dict(zip(("p", "q", "pole"), animio._read_frame(arm, m)))})
    return out


def export_json(armature=None, keys="auto", n_keys=None, tol=None, path=None,
                include_q=True, frame_range=None):
    arm = _armature(armature)
    doc, info = animio.export_anim(bpy.context, arm, _map(arm), keys=keys, n_keys=n_keys,
                                   tol=tol, include_q=include_q, frame_range=frame_range)
    if path:
        aj.dump(doc, path)
    return {"doc": None if path else doc, "path": path, "info": info}


def import_json(doc_or_path, armature=None, frames="keys", new_action=True):
    arm = _armature(armature)
    return animio.import_anim(bpy.context, arm, _map(arm), aj.load(doc_or_path),
                              frames=frames, new_action=new_action)


def set_pose(key, frame=None, armature=None, insert_keys=True):
    """Pose one frame from {"p": ..., "q": ..., "pole": ...} (world, metres). q is in world
    space, or relative to the rest pose when the key has "q_space": "rest" (as in exported
    docs, see export_json)."""
    arm = _armature(armature)
    if key.get("q_space") == "rest" and key.get("q"):
        key = animio.q_from_rest({"q_space": "rest", "keys": [dict(key)]}, arm, _map(arm))["keys"][0]
    reach = animio.apply_pose(bpy.context, arm, _map(arm), key, frame, insert_keys)
    return {"frame": bpy.context.scene.frame_current, "reach_error_m": reach}


def pose_from_library(library, name, frame, root=(0, 0, 0), heading_deg=0.0,
                      armature=None, insert_keys=True):
    """library: a pose library JSON (path or doc); None = the bundled legionary poses."""
    if library is None:
        library = BUNDLED_POSES
    arm = _armature(armature)
    m = _map(arm)
    k = aj.key_from_pose(library, name, frame, root, heading_deg,
                         leg_length=animio.leg_length(arm, m))
    return set_pose(k, frame, armature, insert_keys)


def analyze(armature=None):
    arm = _armature(armature)
    m = _map(arm)
    s = solver.Settings(bpy.context.scene)
    info = solver.analyze(bpy.context, arm, m, s)
    fr = info["frames"]
    return {
        "report": solver.report_text(info),
        "contacts": {e: [[fr[a], fr[b]] for a, b in ccontacts.intervals(c)]
                     for e, c in info["contacts"].items()},
        "slide_m": {e: v * info["m_per_bu"] for e, v in info["slide"].items()},
        "flights": [{k: (fr[v] if k in ("takeoff", "landing") else
                         (float(v) if isinstance(v, (int, float)) else v))
                     for k, v in r.items()} for r in info["flights"]],
        "off_balance_frames": [fr[f] for f, _ in info["balance"]],
        "step_gaps": [[fr[a], fr[b]] for a, b, _, _ in info.get("gaps", [])],
        "warnings": [info["hint_note"]] if info.get("hint_note") else [],
    }


def export_kimodo_npz(path, armature=None, frames=None):
    """Write the armature's animation (scene range) as a Kimodo NPZ on the SOMA77 skeleton.
    Foot contacts come from the same analysis as Fix (Kimodo's stored contacts if loaded,
    else found from the motion), split into heel and toe bits."""
    arm = _armature(armature)
    m = _map(arm)
    sc = bpy.context.scene
    s = solver.Settings(sc)
    info = solver.analyze(bpy.context, arm, m, s)
    fr = info["frames"]
    if frames is not None:
        a, b = frames
        idx = [i for i, f in enumerate(fr) if a <= f <= b]
    else:
        idx = list(range(len(fr)))
    feet = {e: info["contacts"][e][idx] for e in ("foot_L", "foot_R") if e in info["contacts"]}
    for e, (heel, toe) in (info.get("pivots") or {}).items():
        feet["heel_" + e[-1]], feet["toe_" + e[-1]] = heel[idx], toe[idx]
    out = kexport.export_npz(bpy.context, arm, path, frames=[fr[i] for i in idx], feet=feet,
                             fps=s.fps, m_per_bu=s.m_per_bu)
    out["contacts"] = {e: int(feet[e].sum()) for e in ("foot_L", "foot_R") if e in feet}
    return out


def fix(armature=None):
    arm = _armature(armature)
    bpy.context.view_layer.objects.active = arm
    res = bpy.ops.cascadeur_lite.fix()
    return {"result": list(res), "after": analyze(armature)}


def resample(doc_or_path, n_keys=None, tol=None, peaks=True):
    doc, info = aj.resample(aj.load(doc_or_path), n_keys, tol, peaks)
    return {"doc": doc, "info": info}


def _chain(arm, top, stop):
    """Bones from top up the parents to stop (stop not included), top first."""
    out, b = [], arm.pose.bones.get(top) if top else None
    while b is not None and b.name != stop:
        out.append(b)
        b = b.parent
    return out if b is not None else []


def _bag(ob):
    """The F-curve collection of the object's action (layered actions since Blender 4.4)."""
    ad = ob.animation_data
    act = ad.action
    if hasattr(act, "layers"):
        from bpy_extras import anim_utils
        return anim_utils.action_ensure_channelbag_for_slot(act, ad.action_slot)
    return act


def _fc_get(bag, path, n):
    return [bag.fcurves.find(path, index=i) for i in range(n)]


def _bake_span(fcs, a, b):
    """Every fcurve gets a key on each integer frame a..b at the value it has there now,
    so later key edits next to the span leave these frames exactly as they are."""
    vals = [[fc.evaluate(x) for x in range(a, b + 1)] if fc else None for fc in fcs]
    for fc, vs in zip(fcs, vals):
        if fc is None:
            continue
        for x, v in zip(range(a, b + 1), vs):
            fc.keyframe_points.insert(x, v, options={"FAST"})
        fc.update()


def _span(fcs, a, b):
    """The integer span from the last key at or before a to the first key at or after b."""
    lo, hi = a, b
    for fc in fcs:
        if fc is None or not len(fc.keyframe_points):
            continue
        xs = [k.co.x for k in fc.keyframe_points]
        before = [x for x in xs if x <= a]
        after = [x for x in xs if x >= b]
        if before:
            lo = min(lo, int(math.floor(max(before))))
        if after:
            hi = max(hi, int(math.ceil(min(after))))
    return lo, hi


def _hold_keys(arm, f, hs):
    """Hit-stop by moving keys: everything after frame f moves hs frames later and the
    pose of frame f is held in between. Frames up to f stay exactly as they are."""
    fcs = list(_bag(arm).fcurves)
    for fc in fcs:
        lo, hi = _span([fc], f, f + 1)
        _bake_span([fc], lo, hi)
    for fc in fcs:
        v = fc.evaluate(f)
        for k in sorted(fc.keyframe_points, key=lambda k: -k.co.x):
            if k.co.x > f + 1e-6:
                k.co.x += hs
                k.handle_left.x += hs
                k.handle_right.x += hs
        for x in range(f + 1, f + hs + 1):
            fc.keyframe_points.insert(x, v, options={"FAST"})
        fc.update()


def _hit_add(att, ev, victim, gain, attacker_armature):
    from mathutils import Quaternion, Vector
    if not victim:
        raise ValueError("the \"add\" reaction needs the victim armature (its own motion)")
    arm = _armature(victim)
    if not arm.animation_data or not arm.animation_data.action:
        raise ValueError(f"{arm.name} has no action to add the flinch to")
    m = _map(arm)
    sc = bpy.context.scene
    f = int(ev["frame"])
    vdoc, _ = animio.export_anim(bpy.context, arm, m, keys="all", include_q=False,
                                 frame_range=(f, f))
    vdoc.setdefault("rig", {}).setdefault("mass", float(sc.cascadeur_lite.body_mass))
    fl = impact.flinch(att, vdoc, ev, gain)
    info = fl["info"]
    hs = int(fl["hitstop"])
    out = {"info": info}
    if hs > 0 and attacker_armature:
        _hold_keys(arm, f, hs)
        arm_a = _armature(attacker_armature)
        if arm_a.animation_data and arm_a.animation_data.action:
            _hold_keys(arm_a, f, hs)
        sc.frame_end += hs
    elif hs > 0:
        info["hitstop_skipped"] = hs   # no attacker to keep in step: no hit-stop
        info["hitstop"] = hs = 0
    t0 = f + hs
    n = len(fl["lean"]) - 1
    info["reaction_start"], info["reaction_end"] = t0, t0 + n
    axis = Vector(tuple(float(x) for x in fl["axis"]))
    spine = _chain(arm, m.get("chest"), m.get("hips"))
    neck = _chain(arm, m.get("head"), spine[0].name if spine else None) if spine else []
    arms_ = [arm.pose.bones[m[r]] for r in ("upper_arm_L", "upper_arm_R")
             if m.get(r) and m[r] in arm.pose.bones]
    if not spine:
        raise ValueError("no spine between the hips and the chest in the bone map")
    share = [(b, "lean", 1.0 / len(spine)) for b in spine] + \
            [(b, "head", 1.0 / max(len(neck), 1)) for b in neck] + [(b, "arm", 1.0) for b in arms_]
    frames = list(range(t0, t0 + n + 1))
    W3 = arm.matrix_world.to_3x3().normalized()
    world = {}                     # the bones' own orientation before the flinch
    for x in frames:
        sc.frame_set(x)
        for b, _, _ in share:
            world[(b.name, x)] = (W3 @ b.matrix.to_3x3()).normalized()
    act = _bag(arm)
    changed = []
    for b, kind, w in share:
        mode_ = b.rotation_mode
        if mode_ == "AXIS_ANGLE":
            continue
        quat = mode_ == "QUATERNION"
        path = f'pose.bones["{b.name}"].' + ("rotation_quaternion" if quat else "rotation_euler")
        nch = 4 if quat else 3
        fcs = _fc_get(act, path, nch)
        cur = list(b.rotation_quaternion) if quat else list(b.rotation_euler)
        for i in range(nch):
            if fcs[i] is None:
                try:
                    fcs[i] = act.fcurves.new(path, index=i, group_name=b.name)
                except TypeError:     # Blender before 4.4
                    fcs[i] = act.fcurves.new(path, index=i, action_group=b.name)
                fcs[i].keyframe_points.insert(sc.frame_start, cur[i])
        lo, hi = _span(fcs, t0, t0 + n)
        _bake_span(fcs, lo, hi)
        for i, x in enumerate(frames):
            ang = float(fl[kind][i]) * w
            if abs(ang) < 1e-9:
                continue
            Wb = world[(b.name, x)]
            q_add = Quaternion((Wb.inverted() @ axis).normalized(), ang)
            vals = [fc.evaluate(x) for fc in fcs]
            if quat:
                q0 = Quaternion(vals)
                q1 = (q0 @ q_add).normalized()
                if q1.dot(q0) < 0:
                    q1.negate()
                new = list(q1)
            else:
                from mathutils import Euler
                e0 = Euler(vals, mode_)
                new = list((e0.to_quaternion() @ q_add).to_euler(mode_, e0))
            for fc, v in zip(fcs, new):
                fc.keyframe_points.insert(x, v, options={"FAST"})
        for fc in fcs:
            fc.update()
        changed.append(b.name)
    if t0 + n > sc.frame_end:
        sc.frame_end = t0 + n
    sc.frame_set(f)
    info["bones"] = changed
    out["victim_frames"] = [t0, t0 + n]
    return out


def hit_reaction(attacker, victim=None, gain=1.0, mode="auto", kind=None, event=None,
                 library=None, pose="guard", frames="all", attacker_armature=None,
                 victim_out=None, attacker_out=None, hitstop=None, speed=None):
    """Impulse of the attacker's impact event into the victim's reaction.

    attacker: JSON doc or path (needs an "impact" event).
    victim: an armature name in the scene (its own animation is the start
    pose; it is exported, given the reaction and imported back as a new
    action), or None for JSON only (the victim is placed from the pose
    library). attacker_armature: also re-import the attacker with the
    hit-stop added, so both clips share one timeline.
    speed: weapon speed at contact in m/s, for clips whose hand comes in too slowly
    (Kimodo); without it a strike under half the kind's typical speed is raised to it.
    mode "add" (0.12): a flinch on top of the victim's own motion (a death or any clip
    of its own). The victim's action is changed in place, only on the upper-body bones
    and only from the hit on; every frame before the hit stays exactly as it was (no
    JSON round trip). Hit-stop is added only with attacker_armature, by moving the keys
    of both actions, so the two stay on one timeline.
    Returns info (mode, impulse, dv, steps, ...) and the docs or paths."""
    att = aj.load(attacker)
    ev = dict(impact.find_event(att, event))
    if kind:
        ev["kind"] = kind
    if hitstop is not None and hitstop >= 0:
        ev["hitstop"] = int(hitstop)
    if speed:      # m/s at contact; 0/None: the animation's speed (raised if very slow)
        ev["speed"] = float(speed)
    if library is None:
        library = BUNDLED_POSES
    if mode == "add":
        return _hit_add(att, ev, victim, gain, attacker_armature)
    vdoc = None
    if victim:
        arm = _armature(victim)
        vdoc, _ = animio.export_anim(bpy.context, arm, _map(arm), keys="all", include_q=False,
                                     frame_range=tuple(aj.frame_range(att)))
    att2, vdoc2, info = impact.hit(att, vdoc, ev, gain, mode, pose, library)
    out = {"info": info}
    if victim:
        out["import"] = animio.import_anim(bpy.context, _armature(victim), _map(_armature(victim)),
                                           vdoc2, frames=frames, set_range=False)
    if attacker_armature:
        arm_a = _armature(attacker_armature)
        out["attacker_import"] = animio.import_anim(bpy.context, arm_a, _map(arm_a), att2,
                                                    frames=frames, set_range=False)
    sc = bpy.context.scene
    sc.frame_start = min(aj.frame_range(att2)[0], aj.frame_range(vdoc2)[0])
    sc.frame_end = max(aj.frame_range(att2)[1], aj.frame_range(vdoc2)[1])
    for doc, path, key in ((vdoc2, victim_out, "victim"), (att2, attacker_out, "attacker")):
        if path:
            aj.dump(doc, path)
            out[key + "_path"] = path
        else:
            out[key] = doc
    return out
