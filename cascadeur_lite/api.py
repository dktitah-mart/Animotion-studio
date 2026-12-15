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


def _bone_fcs(bag, name):
    pre = f'pose.bones["{name}"].'
    return [fc for fc in bag.fcurves if fc.data_path.startswith(pre)]


def _act_end(arm):
    xs = [k.co.x for fc in _bag(arm).fcurves for k in fc.keyframe_points]
    return int(math.ceil(max(xs))) if xs else bpy.context.scene.frame_end


def _rot_fcs(act, b):
    """The rotation fcurves of a pose bone (made, keyed at frame_start, where missing)."""
    sc = bpy.context.scene
    quat = b.rotation_mode == "QUATERNION"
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
    return fcs, quat


def _add_rotations(arm, layers, t0, n):
    """layers: {bone name: [(world axis, angles per frame from t0), ...]}. Each bone turns
    about the axes by the angles, in its own pose before this change, on frames t0..t0+n.
    The keys around the span are baked first, so every other integer frame stays exact."""
    from mathutils import Euler, Quaternion, Vector
    sc = bpy.context.scene
    pb = arm.pose.bones
    frames = list(range(t0, t0 + n + 1))
    W3 = arm.matrix_world.to_3x3().normalized()
    world = {}
    for x in frames:
        sc.frame_set(x)
        for name in layers:
            world[(name, x)] = (W3 @ pb[name].matrix.to_3x3()).normalized()
    act = _bag(arm)
    changed = []
    for name, lay in layers.items():
        b = pb[name]
        if b.rotation_mode == "AXIS_ANGLE":
            continue
        fcs, quat = _rot_fcs(act, b)
        lo, hi = _span(fcs, t0, t0 + n)
        _bake_span(fcs, lo, hi)
        for i, x in enumerate(frames):
            q_add = Quaternion()
            Wi = world[(name, x)].inverted()
            for axis, angs in lay:
                ang = float(angs[i]) if i < len(angs) else 0.0
                if abs(ang) > 1e-9:
                    q_add = q_add @ Quaternion((Wi @ Vector(axis)).normalized(), ang)
            if abs(q_add.angle) < 1e-9:
                continue
            vals = [fc.evaluate(x) for fc in fcs]
            if quat:
                q0 = Quaternion(vals)
                q1 = (q0 @ q_add).normalized()
                if q1.dot(q0) < 0:
                    q1.negate()
                new = list(q1)
            else:
                e0 = Euler(vals, b.rotation_mode)
                new = list((e0.to_quaternion() @ q_add).to_euler(b.rotation_mode, e0))
            for fc, v in zip(fcs, new):
                fc.keyframe_points.insert(x, v, options={"FAST"})
        for fc in fcs:
            fc.update()
        changed.append(name)
    return changed


def _add_step(arm, m, plan, t0):
    """0.13: the step back of impact.step_back on top of the armature's own motion: the
    hips move along the push and both feet step after it (two-bone IK, each foot keeps
    its own orientation); from the end of the step on the whole clip goes on moved by
    the step distance. Frames before t0 stay exactly as they were. A foot still planted
    is never dragged: it lifts sooner when the hips would pull it out of reach, and the
    hips wait for it (slowed, not stopped, so they never jump)."""
    import numpy as np
    from mathutils import Matrix, Vector
    ctx = bpy.context
    sc = ctx.scene
    pb = arm.pose.bones
    need = ["hips"] + [r + "_" + s for s in ("L", "R") for r in ("thigh", "shin", "foot")]
    miss = [r for r in need if not m.get(r) or m[r] not in pb]
    if miss:
        raise ValueError("the step needs these bones in the map: " + ", ".join(miss))
    hips = pb[m["hips"]]
    d = Vector(tuple(float(x) for x in plan["d"]))
    up = Vector((0.0, 0.0, 1.0))
    W = arm.matrix_world
    legs = {k: [pb[m[r + "_" + k]] for r in ("thigh", "shin", "foot")] for k in ("L", "R")}
    sw = max(W.to_scale())
    reach = {k: (legs[k][0].bone.length + legs[k][1].bone.length) * sw for k in ("L", "R")}
    EXT = 20                       # frames the hips may need past the plan to catch up
    n0 = int(plan["n"])
    src = {}
    for x in range(t0, t0 + n0 + EXT + 1):
        sc.frame_set(x)
        src[x] = {"H": {k: (W @ legs[k][0].head).copy() for k in ("L", "R")},
                  "F": {k: (W @ legs[k][2].matrix).copy() for k in ("L", "R")}}

    def arr(a, i, last):
        return float(a[i]) if i < len(a) else last

    def allowed(pl, i):
        """How far along d the hips may go on frame i with the planted feet in reach."""
        x = t0 + i
        D = float(pl["distance"])
        dz = up * arr(pl["dip"], i, 0.0)
        best = float("inf")
        for k in ("L", "R"):
            a, b = pl["windows"][k]
            if a <= i <= b:
                continue
            H0 = src[x]["H"][k] + dz
            F = src[x]["F"][k].translation
            T = F + d * arr(pl["foot"][k], i, D)
            r = max(0.97 * reach[k], (src[x]["H"][k] - F).length)
            av = H0 - T
            ad = av.dot(d)
            disc = ad * ad - av.length_squared + r * r
            if disc >= 0.0:
                best = min(best, -ad + math.sqrt(disc))
        return best

    # 1. a planted foot that the hips would pull out of reach before its own step lifts sooner
    starts = [plan["windows"][k][0] for k in plan["order"]]
    for j, k in enumerate(plan["order"]):
        for i in range(1, starts[j]):
            if float(plan["hips"][i]) > allowed(plan, i) + 0.005:
                lo = starts[0] + 2 if j == 1 else 1
                starts[j] = max(min(starts[j], i - 1), lo)
                break
        plan = impact.restep(plan, starts)
    n = int(plan["n"])
    D = float(plan["distance"])
    # 2. the hips follow the plan in a warped time that slows where a foot is still planted
    hp = np.asarray(plan["hips"], float)
    mono = np.maximum.accumulate(hp)
    tau, rate, hips_o = 0.0, 1.0, [0.0]
    i = 0
    while i < n + EXT:
        i += 1
        rate = min(1.0, rate + 0.35)
        cand = tau + rate
        lim = allowed(plan, i) if i <= n else float("inf")
        o = float(np.interp(min(cand, n), np.arange(n + 1), hp))
        if o > lim:
            # the latest time whose hips offset is within reach (never going back)
            tl = float(np.interp(max(lim, 0.0), mono, np.arange(n + 1)))
            cand = min(cand, max(tau, tl))
            rate = cand - tau
            o = float(np.interp(min(cand, n), np.arange(n + 1), hp))
        tau = cand
        hips_o.append(o if tau < n else D)
        if tau >= n and i >= n:
            break
    ne = len(hips_o) - 1
    held = max(0.0, max(float(np.interp(min(j, n), np.arange(n + 1), hp)) - hips_o[j]
                        for j in range(ne + 1)))
    end = max(_act_end(arm), t0 + ne)
    act = _bag(arm)
    for b in [hips] + legs["L"] + legs["R"]:
        fcs = _bone_fcs(act, b.name)
        if fcs:
            lo, hi = _span(fcs, t0, end if b is hips else t0 + ne)
            _bake_span(fcs, lo, hi)
    for x in range(t0, end + 1):
        i = x - t0
        o = hips_o[i] if i <= ne else D
        dz = up * arr(plan["dip"], i, 0.0)
        if i == 0 and abs(o) < 1e-9 and dz.length < 1e-9:
            continue                     # the hit frame itself stays as it was
        sc.frame_set(x)
        solver._set_world(arm, hips, Matrix.Translation(d * o + dz) @ (W @ hips.matrix))
        ctx.view_layer.update()
        solver._key_bone(hips, x)
        if i > ne:
            continue
        for k in ("L", "R"):
            th, sh, ft = legs[k]
            F = src[x]["F"][k]
            tgt = F.translation + d * arr(plan["foot"][k], i, D) + up * arr(plan["lift"][k], i, 0.0)
            solver.two_bone_ik(ctx, arm, th, sh, ft, tgt, 1.0, soft=True)
            ctx.view_layer.update()
            loc = (W @ ft.matrix).translation
            solver._set_world(arm, ft, Matrix.LocRotScale(loc, F.to_quaternion(), F.to_scale()))
            ctx.view_layer.update()
            for b in (th, sh, ft):
                solver._key_bone(b, x)
    for fc in act.fcurves:
        fc.update()
    if end > sc.frame_end:
        sc.frame_end = end
    return {"step_m": round(D, 3), "step_order": plan["order"],
            "step_windows": {k: [t0 + a, t0 + b] for k, (a, b) in plan["windows"].items()},
            "step_end": t0 + ne, "moved_frames": [t0, end], "hips_held_cm": round(100 * held, 1)}, ne


def _apply_add(arm, m, fl, t0, step=None, step_scale=1.0, knock=None):
    """The additive layers of a flinch() result fl on the armature, from frame t0:
    upper-body lean, head and arms; an arm knock (side, mode, degrees); a step back."""
    from mathutils import Vector
    n = len(fl["lean"]) - 1
    axis = tuple(float(x) for x in fl["axis"])
    spine = _chain(arm, m.get("chest"), m.get("hips"))
    if not spine:
        raise ValueError("no spine between the hips and the chest in the bone map")
    neck = _chain(arm, m.get("head"), spine[0].name)
    pbs = arm.pose.bones
    layers = {}

    def add(name, ax, angs):
        layers.setdefault(name, []).append((ax, angs))

    for b in spine:
        add(b.name, axis, fl["lean"] / len(spine))
    for b in neck:
        add(b.name, axis, fl["head"] / max(len(neck), 1))
    for r in ("upper_arm_L", "upper_arm_R"):
        if m.get(r) in pbs:
            add(m[r], axis, fl["arm"])
    info = {}
    if knock:
        side, mode, deg = knock
        r = "upper_arm_" + side
        if m.get(r) in pbs:
            ax, angs = impact.arm_knock(fl, side, mode, deg)
            add(m[r], tuple(float(x) for x in ax), angs)
            info["knock"] = {"side": side, "mode": mode, "peak_deg": round(float(deg), 1),
                             "bone": m[r]}
    info["bones"] = _add_rotations(arm, layers, t0, n)
    end = t0 + n
    if step:
        plan = impact.step_back(fl, step, step_scale)
        if plan is None:
            info["step"] = "too small: the push moves the hips less than %.0f cm" % (
                100 * impact.STEP_MIN)
        else:
            st, ne = _add_step(arm, m, plan, t0)
            info.update(st)
            end = max(end, t0 + ne)
    sc = bpy.context.scene
    if end > sc.frame_end:
        sc.frame_end = end
    return info, end


def _hit_add(att, ev, victim, gain, attacker_armature, step=None, push=None, knock=None,
             step_scale=1.0, duration=1.0):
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
    vdoc["fps"] = sc.render.fps / sc.render.fps_base
    fl = impact.flinch(att, vdoc, ev, gain, duration=duration, push=push)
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
    more, end = _apply_add(arm, m, fl, t0, step, step_scale, knock)
    info.update(more)
    info["push_dir"] = [round(float(x), 3) for x in impact._flat(fl["dv"])]
    sc.frame_set(f)
    out["victim_frames"] = [t0, end]
    return out


def hit_preset(name, armature=None, frame=None, attacker=None, other_armature=None,
               strength=1.0, direction=None, yaw=0.0, step="preset", side=None,
               hitstop=0, duration=1.0):
    """0.13: a ready reaction for blows on a shield or a block, on top of the character's
    own clip (changed in place; frames before the hit stay exactly as they were):
      shield_push_back  the shield is driven into the body, the arm folds, a step back
      parry_arm_out     a parry: the blocking arm is thrown outward, a small flinch
      attacker_recoil   the attacker bounces off the shield: weapon arm thrown back, a step
    armature: the character to change (the victim, or the attacker for attacker_recoil).
    frame: the hit frame; or attacker: an attacker JSON (path or doc) with an impact event,
    whose frame and direction are used (attacker_recoil turns the direction round).
    strength scales the push (1 = the preset's own), direction: a world vector of the push
    (default straight back from the character's own facing), yaw: turn it (degrees,
    + to the left). step: "preset", None/False (no step), "auto" or metres. side: the arm
    ("L"/"R", default the preset's: shield L, weapon R). other_armature: the other fighter,
    held in step on the hit-stop (hitstop frames, only with it).
    Returns info (push, lean, knock, step, frames)."""
    if name not in impact.PRESETS:
        raise ValueError(f"unknown preset {name!r} (use {', '.join(impact.PRESETS)})")
    pr = impact.PRESETS[name]
    ev_dir = None
    if attacker is not None:
        att = aj.load(attacker)
        ev = impact.find_event(att, frame if isinstance(frame, int) else None)
        imp = impact.impulse(att, ev, 80.0, 1.0)
        ev_dir = impact._flat(imp["dv"])
        if name == "attacker_recoil":
            ev_dir = -ev_dir
        if frame is None:
            frame = int(ev["frame"])
    if frame is None:
        raise ValueError("give the hit frame (frame=) or an attacker clip with an impact event")
    if direction is None and ev_dir is not None:
        direction = [float(x) for x in ev_dir]
    push = {"name": name, "frame": int(frame), "dv": pr["dv"], "part": pr["part"],
            "direction": direction, "yaw_deg": float(yaw or 0.0),
            "hitstop": int(hitstop or 0)}
    if step == "preset":
        step = pr["step"]
    s0, mode, deg = pr["arm"]
    knock = (side or s0, mode, min(deg * float(strength), 2.2 * deg))
    out = _hit_add(None, {"frame": int(frame)}, armature, float(strength), other_armature,
                   step=step, push=push, knock=knock, duration=duration)
    out["info"]["preset"] = name
    out["info"]["about"] = pr["about"]
    return out


def turn_fall(armature=None, yaw=30.0, frame=None, ramp=0.4, release=0.2):
    """0.13: turn the direction a clip falls (or travels) by yaw degrees (+ to the left,
    seen from above), from frame on: the body turns about the vertical line through its
    feet at that frame, gradually over ramp seconds, so it falls off to the side instead
    of onto the attacker. A foot still planted at frame stays where it is until it
    leaves the floor and then joins the turn over release seconds (no sliding), and the
    body's facing turns with the last of them (the path of the hips turns at once); frames
    before frame stay exactly as they were. The clip is changed in place.
    Returns info: pivot, frames, the feet held and for how long."""
    import numpy as np
    from mathutils import Matrix, Vector
    arm = _armature(armature)
    if not arm.animation_data or not arm.animation_data.action:
        raise ValueError(f"{arm.name} has no action to turn")
    m = _map(arm)
    ctx = bpy.context
    sc = ctx.scene
    pb = arm.pose.bones
    need = ["hips"] + [r + "_" + s for s in ("L", "R") for r in ("thigh", "shin", "foot")]
    miss = [r for r in need if not m.get(r) or m[r] not in pb]
    if miss:
        raise ValueError("turning the fall needs these bones in the map: " + ", ".join(miss))
    f = int(sc.frame_start if frame is None else frame)
    end = _act_end(arm)
    if f >= end:
        raise ValueError(f"frame {f} is at or after the clip's end ({end})")
    fps = sc.render.fps / sc.render.fps_base
    nr = max(1, int(round(float(ramp) * fps)))
    nrel = max(1, int(round(float(release) * fps)))
    W = arm.matrix_world
    hips = pb[m["hips"]]
    legs = {k: [pb[m[r + "_" + k]] for r in ("thigh", "shin", "foot")] for k in ("L", "R")}
    info = solver.analyze(ctx, arm, m, solver.Settings(sc))
    fr = list(info["frames"])
    cont = {}
    for k in ("L", "R"):
        c = info["contacts"].get("foot_" + k)
        cont[k] = {fr[i]: bool(c[i]) for i in range(len(fr))} if c is not None else {}
    held = {}
    for k in ("L", "R"):
        x = f
        while cont[k].get(x, False) and x <= end:
            x += 1
        held[k] = x if cont[k].get(f, False) else None   # first frame the foot is off
    src = {}
    for x in range(f, end + 1):
        sc.frame_set(x)
        src[x] = {"h": (W @ hips.matrix).copy(), "F": {k: (W @ legs[k][2].matrix).copy() for k in "LR"},
                  "T": {k: (W @ legs[k][0].head).copy() for k in "LR"}}
    sw = max(W.to_scale())
    reach = {k: (legs[k][0].bone.length + legs[k][1].bone.length) * sw for k in "LR"}
    a_prev, waited = 0.0, 0.0
    P = (src[f]["F"]["L"].translation + src[f]["F"]["R"].translation) * 0.5
    P.z = 0.0
    yaw_r = math.radians(float(yaw))

    def th(x):
        u = min(max((x - f) / nr, 0.0), 1.0)
        return yaw_r * u * u * (3 - 2 * u)

    def Rz(a):
        T = Matrix.Translation(P)
        return T @ Matrix.Rotation(a, 4, "Z") @ T.inverted()

    def th_foot(k, x):
        if held[k] is None:
            return th(x)
        if x < held[k]:
            return 0.0
        u = min(max((x - held[k] + 1) / nrel, 0.0), 1.0)
        return th(x) * u * u * (3 - 2 * u)

    ik_end = f
    for k in "LR":
        if held[k] is not None:
            ik_end = max(ik_end, min(end, held[k] + nrel))
    act = _bag(arm)
    for b in [hips] + legs["L"] + legs["R"]:
        fcs = _bone_fcs(act, b.name)
        if fcs:
            lo, hi = _span(fcs, f, end if b is hips else ik_end)
            _bake_span(fcs, lo, hi)
    for x in range(f + 1, end + 1):
        sc.frame_set(x)
        # the hips' path turns about the feet at once; the body itself (its facing) turns
        # with the feet, so legs still planted are not twisted round
        Hs = src[x]["h"]
        a_o = min(th_foot(k, x) for k in "LR")

        def hips_at(a):
            return Matrix.Translation(Rz(a) @ Hs.translation) @ Matrix.Rotation(a_o, 4, "Z") @ \
                Matrix.LocRotScale(None, Hs.to_quaternion(), Hs.to_scale())

        def in_reach(Mh):
            for k in "LR":
                if held[k] is None or x >= held[k]:
                    continue
                Hn = Mh @ Hs.inverted() @ src[x]["T"][k]
                F = src[x]["F"][k].translation
                if (Hn - F).length > max(0.97 * reach[k], (src[x]["T"][k] - F).length) + 1e-4:
                    return False
            return True

        a = th(x)
        step_max = 2.0 * abs(yaw_r) / nr      # catching up after a wait: no jump
        a = a_prev + max(-step_max, min(step_max, a - a_prev))
        if not in_reach(hips_at(a)):
            # a planted foot would be pulled: the hips' path turns only as far as it reaches
            lo_, hi_ = a_prev, a
            for _ in range(20):
                mid = 0.5 * (lo_ + hi_)
                if in_reach(hips_at(mid)):
                    lo_ = mid
                else:
                    hi_ = mid
            waited = max(waited, abs(a - lo_))
            a = lo_
        a_prev = a
        solver._set_world(arm, hips, hips_at(a))
        ctx.view_layer.update()
        solver._key_bone(hips, x)
        if x > ik_end:
            continue
        for k in "LR":
            th_, sh_, ft = legs[k]
            Ft = Rz(th_foot(k, x)) @ src[x]["F"][k]
            solver.two_bone_ik(ctx, arm, th_, sh_, ft, Ft.translation, 1.0, soft=True)
            ctx.view_layer.update()
            loc = (W @ ft.matrix).translation
            solver._set_world(arm, ft, Matrix.LocRotScale(loc, Ft.to_quaternion(), Ft.to_scale()))
            ctx.view_layer.update()
            for b in (th_, sh_, ft):
                solver._key_bone(b, x)
    for fc in act.fcurves:
        fc.update()
    sc.frame_set(f)
    return {"yaw_deg": float(yaw), "frame": f, "pivot": [round(float(v), 3) for v in P],
            "ramp_frames": [f, f + nr], "feet_held_until": {k: v for k, v in held.items()},
            "ik_frames": [f + 1, ik_end], "end": end,
            "path_waited_deg": round(math.degrees(waited), 1)}


def _point(arm, m, spec, toward=None):
    """World point of a point spec: a role ("hand_R", "head", "chest") or a bone name, or a
    dict {"bone": role or name, "along": metres along the bone from its head (a sword
    tip: "along": 0.9), "local": [x, y, z] in the bone's own axes, metres}.
    0.14: {"object": name} is an object's or an empty's origin (a shield, a sword, or a
    point made with add_point), "local" then in the object's axes, metres; "closest": true
    on a mesh object takes its vertex nearest to the other side's point (the shield rim
    or the blade edge that meets the target). A plain string that is no bone or role but
    an object's name works too. "radius": metres from the point toward the other side
    (the face is ~0.1 in front of the head's middle, the belly ~0.12 from the spine)."""
    from mathutils import Vector
    if isinstance(spec, str):
        spec = ({"object": spec} if spec not in arm.pose.bones and spec not in m
                and spec in bpy.data.objects else {"bone": spec})
    if spec.get("object"):
        ob = bpy.data.objects.get(spec["object"])
        if ob is None:
            raise ValueError(f"no object {spec['object']!r}")
        Mw = ob.matrix_world
        if spec.get("closest") and ob.type == "MESH" and toward is not None:
            dg = bpy.context.evaluated_depsgraph_get()
            me = ob.evaluated_get(dg).to_mesh()
            try:
                tw = Vector(toward)
                best = min((Mw @ v.co for v in me.vertices), key=lambda c: (c - tw).length,
                           default=Mw.to_translation())
            finally:
                ob.evaluated_get(dg).to_mesh_clear()
            c = Vector(best)
        else:
            c = Mw.to_translation() + Mw.to_3x3().normalized() @ Vector(spec.get("local", (0.0, 0.0, 0.0)))
    else:
        name = spec.get("bone", "chest")
        name = m.get(name, name)
        if name not in arm.pose.bones:
            raise ValueError(f"no bone or role {spec.get('bone')!r} on {arm.name}")
        b = arm.pose.bones[name]
        Mw = arm.matrix_world @ b.matrix
        s = 1.0 / max(max(arm.matrix_world.to_scale()), 1e-9)
        loc = Vector(spec.get("local", (0.0, 0.0, 0.0))) * s
        loc.y += float(spec.get("along", 0.0)) * s
        if spec.get("bone") == "head" and "along" not in spec and "local" not in spec:
            loc.y += 0.5 * b.length              # the middle of the head, not the neck joint
        c = Mw @ loc
    r = float(spec.get("radius", 0.0))
    if r and toward is not None:
        dv = Vector(toward) - c
        if dv.length > 1e-6:
            c = c + dv.normalized() * min(r, dv.length)
    return c


def add_point(armature, name, bone="hand_R", local=(0.0, 0.0, 0.0)):
    """0.14: an empty that follows a bone, for fit_pair points the rig has no bone for
    (the shield rim, the blade tip): made at the bone's head + local (bone axes, metres),
    then moved by hand to the rim or tip once per rig and used as {"object": name}.
    An empty that already exists under that name is kept where it is."""
    from mathutils import Matrix, Vector
    arm = _armature(armature)
    m = _map(arm)
    bn = m.get(bone, bone)
    if bn not in arm.pose.bones:
        raise ValueError(f"no bone or role {bone!r} on {arm.name}")
    ob = bpy.data.objects.get(name)
    if ob is not None:
        return {"object": ob.name, "bone": ob.parent_bone, "created": False}
    ob = bpy.data.objects.new(name, None)
    ob.empty_display_type = "SPHERE"
    ob.empty_display_size = 0.03
    (arm.users_collection[0] if arm.users_collection else bpy.context.scene.collection).objects.link(ob)
    ob.parent = arm
    ob.parent_type = "BONE"
    ob.parent_bone = bn
    bpy.context.view_layer.update()
    pb = arm.pose.bones[bn]
    s = 1.0 / max(max(arm.matrix_world.to_scale()), 1e-9)
    ob.matrix_world = arm.matrix_world @ pb.matrix @ Matrix.Translation(Vector(local) * s)
    bpy.context.view_layer.update()
    return {"object": ob.name, "bone": bn, "created": True}


def _pair_points(A, mA, V, mV, h):
    """One hit's two points; "closest" and "radius" look at the other side's point."""
    import numpy as np
    ps, ts = h.get("point", "hand_R"), h.get("target", "chest")
    q0 = _point(V, mV, ts)
    p = _point(A, mA, ps, toward=q0)
    q = _point(V, mV, ts, toward=p)
    return np.array(p), np.array(q)


def fit_pair(attacker, victim, hits, move="victim", turn=False, keep_floor=True):
    """0.13: place two fighters so their clips meet: move one armature (its object, the
    animation itself is not touched) so that each hit lands on its frame.

    hits: a list of {"frame": f, "point": spec on the attacker, "target": spec on the
    victim, "offset": [x, y, z] metres (where the point should be against the target,
    world), "weight": 1}; specs as in _point: a role, a bone, or {"bone", "along",
    "local"}. E.g. the shield rim into the face on frame 12 and the sword tip into the
    belly on frame 20. With one hit the move is exact; with more it is the least-squares
    best, and each hit's miss is reported. move: "victim" or "attacker". turn: also turn
    the moved one about the vertical (through its hips) for a better fit, at most 60
    degrees (or turn= that many degrees).
    keep_floor: move only across the floor (no lifting or sinking).
    Returns {"moved", "offset", "turn_deg", "hits": [{"frame", "miss_cm", "height_miss_cm"}]};
    a height miss cannot be moved away on the floor: retime or change the clip for it."""
    import numpy as np
    from mathutils import Matrix, Vector
    A, V = _armature(attacker), _armature(victim)
    mA, mV = _map(A), _map(V)
    sc = bpy.context.scene
    mov, mm = (V, mV) if move == "victim" else (A, mA)
    hits = [dict(h) for h in hits]
    if not hits:
        raise ValueError("give at least one hit: {frame, point, target}")
    pts, wts = [], []
    for h in hits:
        sc.frame_set(int(h["frame"]))
        p, q = _pair_points(A, mA, V, mV, h)
        off = np.array(h.get("offset", (0.0, 0.0, 0.0)), float)
        # the moved one's point and where it must go
        if mov is V:
            pts.append((q, p - off))
        else:
            pts.append((p, q + off))
        wts.append(float(h.get("weight", 1.0)))
    w = np.array(wts) / max(sum(wts), 1e-9)
    src = np.array([a for a, _ in pts])
    dst = np.array([b for _, b in pts])
    ang = 0.0
    c0 = Vector(_point(mov, mm, "hips")) if turn else None
    if turn and len(hits) > 1:
        a2 = src[:, :2] - (src * w[:, None]).sum(0)[:2]
        b2 = dst[:, :2] - (dst * w[:, None]).sum(0)[:2]
        num = float((w * (a2[:, 0] * b2[:, 1] - a2[:, 1] * b2[:, 0])).sum())
        den = float((w * (a2[:, 0] * b2[:, 0] + a2[:, 1] * b2[:, 1])).sum())
        lim = math.radians(60.0 if turn is True else float(turn))
        ang = max(-lim, min(lim, math.atan2(num, den)))
    R = np.eye(3)
    if ang:
        R = np.array(Matrix.Rotation(ang, 3, "Z"))
        c = np.array(c0)
        src = (src - c) @ R.T + c
    t = ((dst - src) * w[:, None]).sum(0)
    if keep_floor:
        t[2] = 0.0
    M = Matrix.Translation(Vector(t))
    if ang:
        T = Matrix.Translation(c0)
        M = M @ T @ Matrix.Rotation(ang, 4, "Z") @ T.inverted()
    mov.matrix_world = M @ mov.matrix_world
    bpy.context.view_layer.update()
    # 0.14: "radius" and "closest" points depend on where the other side is: refine
    if any(isinstance(h.get(k), dict) and (h[k].get("radius") or h[k].get("closest"))
           for h in hits for k in ("point", "target")):
        for _ in range(4):
            res = []
            for h in hits:
                sc.frame_set(int(h["frame"]))
                p, q = _pair_points(A, mA, V, mV, h)
                off = np.array(h.get("offset", (0.0, 0.0, 0.0)), float)
                res.append((p - off - q) if mov is V else (q + off - p))
            dt = (np.array(res) * w[:, None]).sum(0)
            if keep_floor:
                dt[2] = 0.0
            if float(np.linalg.norm(dt)) < 1e-4:
                break
            t = t + dt
            mov.matrix_world = Matrix.Translation(Vector(dt)) @ mov.matrix_world
            bpy.context.view_layer.update()
    out = []
    for h in hits:
        sc.frame_set(int(h["frame"]))
        p, q = _pair_points(A, mA, V, mV, h)
        off = np.array(h.get("offset", (0.0, 0.0, 0.0)), float)
        e = p - q - off
        out.append({"frame": int(h["frame"]), "miss_cm": round(100 * float(np.linalg.norm(e)), 1),
                    "height_miss_cm": round(100 * float(e[2]), 1)})
    return {"moved": mov.name, "offset": [round(float(x), 3) for x in t],
            "turn_deg": round(math.degrees(ang), 1), "hits": out}


def hit_reaction(attacker, victim=None, gain=1.0, mode="auto", kind=None, event=None,
                 library=None, pose="guard", frames="all", attacker_armature=None,
                 victim_out=None, attacker_out=None, hitstop=None, speed=None, step=None,
                 spine_max_deg=None):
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
    of both actions, so the two stay on one timeline. step (0.13, "add" only): "auto" or
    metres: a step back with both feet along the push, the clip goes on moved by it.
    spine_max_deg (0.14, fall): how far the lower back may bend past its pose at the
    hit, the pelvis takes the rest of the turn; default 8, 90 or more = no cap (0.12).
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
        return _hit_add(att, ev, victim, gain, attacker_armature, step=step)
    vdoc = None
    if victim:
        arm = _armature(victim)
        vdoc, _ = animio.export_anim(bpy.context, arm, _map(arm), keys="all", include_q=False,
                                     frame_range=tuple(aj.frame_range(att)))
    att2, vdoc2, info = impact.hit(att, vdoc, ev, gain, mode, pose, library,
                                   spine_max_deg=spine_max_deg)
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
