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
import copy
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


def lock_feet(armature=None, frames=None, reach=0.965, fade=None, floor=True, snap=0.08):
    """0.16: offline foot locking for a baked clip (the idea of foot placement in UE's GASP,
    done once before baking instead of every frame in the game). Finds the frames each foot
    stands (the clip's own contacts if it has them, else from height and speed), pins the
    foot there (no slide, keeps its heading, nothing under the floor, a foot hanging up
    to `snap` m above the floor is put down) and, where the leg
    cannot reach the pinned foot, lowers the hips just enough for a bend in the knee. Flight
    correction stays off: only the feet and the hips' height change. Keys every frame of
    the range. Returns the contacts found, the hips drop and the slide left after."""
    arm = _armature(armature)
    m = _map(arm)
    sc = bpy.context.scene
    keep = (sc.frame_start, sc.frame_end)
    if frames is not None:
        sc.frame_start, sc.frame_end = int(frames[0]), int(frames[1])
    try:
        s = solver.Settings(sc)
        s.fix_flight = False
        s.fix_contacts = True
        s.lock_rotation = True
        s.fix_floor = bool(floor)
        s.fix_reach = True
        s.reach = float(reach)
        s.snap = float(snap)
        if fade is not None:
            s.fade = int(fade)
        bpy.context.view_layer.objects.active = arm
        before = solver.analyze(bpy.context, arm, m, s)
        info = solver.fix(bpy.context, arm, m, s)
        fr = info["frames"]
        after = analyze(arm.name)
    finally:
        sc.frame_start, sc.frame_end = keep
    return {"contacts": {e: [[fr[a], fr[b]] for a, b in ccontacts.intervals(c)]
                         for e, c in info["contacts"].items()},
            "slide_before_m": {e: round(v * before["m_per_bu"], 4)
                               for e, v in before["slide"].items()},
            "slide_after_m": after["slide_m"],
            "put_down_m": info.get("put_down", {}),
            "kept_clean": info.get("kept_clean", []),
            "reach_drop": info.get("reach_drop", {"max_m": 0.0, "frames": []})}


def _doc(doc_or_path):
    if isinstance(doc_or_path, str):
        return aj.load(doc_or_path)
    return doc_or_path


def lock_feet_json(doc_or_path, path=None, **kw):
    """0.16, no Blender scene needed: foot locking on a JSON clip (core/footlock.py).
    Returns {"doc", "report"}; writes the doc to path if given."""
    from .core import footlock
    doc, rep = footlock.lock_feet(_doc(doc_or_path), **kw)
    if path:
        __import__("json").dump(doc, open(path, "w"), indent=1)
    return {"doc": doc, "report": rep}


def stitch(clips, blend=6, armature=None, import_anim=True, lock=True, path=None):
    """0.16: join clips into one combo (core/stitch.py): for each pair it finds the closest
    pose between the end of one clip and the start of the next (pose and speed, as in motion
    matching), joins there and blends the gap; a foot that has to move gets a short step.
    clips: JSON docs or paths. lock=True runs foot locking on the result. Imports every
    frame onto the armature unless import_anim=False.
    Returns {"doc", "joins", "lock", "import"}."""
    from .core import stitch as st, footlock
    docs = [_doc(c) for c in clips]
    doc, joins = st.chain(docs, blend=blend)
    rep = None
    if lock:
        doc, rep = footlock.lock_feet(doc)
    out = {"doc": doc, "joins": joins, "lock": rep}
    if path:
        __import__("json").dump(doc, open(path, "w"), indent=1)
    if import_anim:
        out["import"] = import_json(doc, armature=armature, frames="all")
    return out


def warp_strike(doc_or_path, distance=None, angle_deg=0.0, height=None, armature=None,
                import_anim=True, path=None, **kw):
    """0.16: fit a strike to another distance and angle to the target (core/warp.py, the
    motion-warping idea from UE, done offline). The body moves from the start of the
    wind-up to the impact; a foot that would have to slide takes a short step instead.
    Returns {"doc", "report", "import"}."""
    from .core import warp
    doc, rep = warp.warp(_doc(doc_or_path), distance=distance, angle_deg=angle_deg,
                         height=height, **kw)
    out = {"doc": doc, "report": rep}
    if path:
        __import__("json").dump(doc, open(path, "w"), indent=1)
    if import_anim:
        out["import"] = import_json(doc, armature=armature, frames="all")
    return out


def warp_variants(doc_or_path, distances=(0.9, 1.1, 1.3), angles=(-30.0, 0.0, 30.0), folder=None):
    """0.16: many baked-ready strikes from one: every distance x angle. Writes each to
    folder/<name>.json if folder is given. Returns {name: report}."""
    from .core import warp
    docs, reps = warp.variants(_doc(doc_or_path), distances=distances, angles=angles)
    if folder:
        os.makedirs(folder, exist_ok=True)
        for n, d in docs.items():
            __import__("json").dump(d, open(os.path.join(folder, n + ".json"), "w"), indent=1)
    return reps


def strike(kind="thrust", frame=1, armature=None, import_anim=True, **kw):
    """0.15: a phased strike ("thrust", "cut", "shield_bash"): anticipation, the pelvis ->
    chest -> shoulder -> hand chain, a lunge, peak hand speed on the contact frame,
    follow-through and recovery (core/strikes.py). Fitted to the armature's own leg, arm
    and shoulders, imported onto it unless import_anim=False. Extra keywords go to
    strikes.make_strike (target, lunge, speed, anticipation, follow, recover).
    Returns {"doc", "note", "phases", "import"}."""
    from .core import strikes
    arm = _armature(armature)
    m = _map(arm)
    k0 = animio.leg_length(arm, m) / 0.9
    rb = lambda n: arm.matrix_world @ arm.data.bones[m[n]].head_local
    so, al = None, None
    if all(n in m for n in ("chest", "upper_arm_L", "upper_arm_R", "forearm_L", "forearm_R",
                            "hand_L", "hand_R")):
        so = {s: tuple((rb("upper_arm_" + s) - rb("chest")) / k0) for s in "LR"}
        al = sum((rb("upper_arm_" + s) - rb("forearm_" + s)).length
                 + (rb("forearm_" + s) - rb("hand_" + s)).length for s in "LR") / 2 / k0
    doc = strikes.make_strike(kind, start=int(frame), arm_length=al, shoulder_offset=so, **kw)
    doc = aj.scale_doc(doc, k0)
    out = {"doc": doc, "note": doc.get("note"), "phases": doc.get("phases")}
    if import_anim:
        out["import"] = import_json(doc, armature=arm.name, frames="keys")
    return out


def _arm_fit(arm, m):
    """(leg scale k0 against the 0.9 m template, shoulder offsets, arm length) of this rig."""
    k0 = animio.leg_length(arm, m) / 0.9
    rb = lambda n: arm.matrix_world @ arm.data.bones[m[n]].head_local
    so, al = None, None
    if all(n in m for n in ("chest", "upper_arm_L", "upper_arm_R", "forearm_L", "forearm_R",
                            "hand_L", "hand_R")):
        so = {s: tuple((rb("upper_arm_" + s) - rb("chest")) / k0) for s in "LR"}
        al = sum((rb("upper_arm_" + s) - rb("forearm_" + s)).length
                 + (rb("forearm_" + s) - rb("hand_" + s)).length for s in "LR") / 2 / k0
    return k0, so, al


def _foot_fit(arm, m, k0):
    """0.24: (ball_fwd, ankle_h, toe_h) of this rig's feet in template units (see
    core/gait.py _rig_foot), averaged over both feet; None when a foot has no toe bone."""
    W = arm.matrix_world
    vals = []
    for s in "LR":
        if m.get("foot_" + s) not in arm.data.bones:
            return None
        fb = arm.data.bones[m["foot_" + s]]
        if not fb.children:
            return None
        A, T = W @ fb.head_local, W @ fb.children[0].head_local
        ah = solver.rest_ankle_height(arm, arm.pose.bones[fb.name])
        vals.append((math.hypot(T.x - A.x, T.y - A.y), ah, ah + (T.z - A.z)))
    bf, ah, th = (sum(v[i] for v in vals) / len(vals) / k0 for i in range(3))
    if not (0.05 < bf < 0.3 and 0.0 <= th < ah):
        return None
    return (round(bf, 4), round(ah, 4), round(th, 4))



_FINGERS = ("Index", "Middle", "Ring", "Pinky", "Thumb")


def hand_curl(armature=None, amount=0.6, frames=None, sides="LR"):
    """0.33: curl the fingers into a loose fist (amount 0 = the rest hand, 1 = a closed
    fist), keyed on `frames` (default: the scene range ends). Finds finger bones by name
    (Index, Middle, Ring, Pinky, Thumb with 1/2/3, Left/Right or _l/_r), bends each joint
    toward the palm: the palm normal is taken from the hand to the index and pinky roots,
    so it works whatever the bones' roll. The thumb bends half as much. A rig with no
    finger bones is left as it is. Returns the number of bones keyed."""
    from mathutils import Quaternion, Vector
    arm = _armature(armature)
    bones = arm.data.bones
    if frames is None:
        sc = bpy.context.scene
        frames = (sc.frame_start, sc.frame_end)
    n = 0
    for s in sides:
        side = ("Left", "_l", ".l", "_L", ".L") if s == "L" else ("Right", "_r", ".r", "_R", ".R")

        def find(fg, j):
            for b in bones:
                nm = b.name
                if fg.lower() in nm.lower() and nm.endswith(str(j)) and any(t in nm for t in side):
                    return b
            return None
        i1, p1 = find("Index", 1), find("Pinky", 1)
        if i1 is None or p1 is None or i1.parent is None:
            continue
        hand = i1.parent
        while hand.parent is not None and "hand" not in hand.name.lower():
            hand = hand.parent
        h0 = hand.head_local
        fwd = ((i1.head_local + p1.head_local) * 0.5 - h0).normalized()
        across = (i1.head_local - p1.head_local).normalized()
        palm = fwd.cross(across).normalized()      # palm side for a left hand
        if s == "R":
            palm = -palm
        for fg in _FINGERS:
            for j in (1, 2, 3):
                b = find(fg, j)
                if b is None:
                    continue
                d = (b.tail_local - b.head_local).normalized()
                ax = d.cross(palm)                  # turns the bone's tip toward the palm
                if ax.length < 1e-6:
                    continue
                ax.normalize()
                ang = math.radians((55.0 if j == 1 else 70.0 if j == 2 else 45.0) * amount)
                if fg == "Thumb":
                    ang *= 0.45
                loc = b.matrix_local.to_3x3().inverted() @ ax
                pb = arm.pose.bones[b.name]
                pb.rotation_mode = "QUATERNION"
                pb.rotation_quaternion = Quaternion(loc.normalized(), ang)
                for f in frames:
                    pb.keyframe_insert("rotation_quaternion", frame=f)
                n += 1
    return n


def walk(armature=None, in_place=True, cycles=1, cycle_s=1.1, step_m=0.62, import_anim=True,
         overlap=0.0, props=False, prop_objects=None, fist=None, **kw):
    """0.17: a relaxed walk cycle (core/gait.py): heel-to-toe foot roll, pelvis bob, sway and
    turn, chest counter-turn, arm swing, level head. Fitted to the armature's leg and arms.
    in_place=True: the game clip (move the character at doc["walk"]["speed_mps"]); False:
    walks forward along -Y, `cycles` times. The last frame equals the first (loops).
    0.18: load="battle" | "march" | "armour" | a list of core.load items (body_kg=70) puts
    the kit's weight into the walk: trunk lean, lower hips, held shield, shorter quicker steps;
    doc["load"] has the numbers and the Pandolf metabolic estimate.
    0.19: variation=1.0 (natural; 0 = off) with cycles=K > 1, in place too: K different gait
    cycles in one loop, no two steps alike (seed picks the pattern).
    0.20: overlap=1.0 lets the head and hands follow through (core/secondary.py);
    props=True bakes a swinging scabbard and, with a held shield, a lagging shield onto
    empties CL_scabbard / CL_shield parented to the armature (prop_objects={"shield":
    "MyShield"} bakes onto your own objects instead).
    0.23: slope=degrees (+ uphill) or stairs="up" | "down" (stair_rise=0.17, stair_tread=0.29
    m, real sizes on this rig): see core/gait.py _ground. doc["walk"]["ground"]["grade"] is
    the height the root gains per metre (in place: move the character up the slope).
    0.24: the rig's own foot (toe joint ahead of the ankle, ankle and toe heights) is read
    from the armature, so the toe joint stays planted at push-off (the jog slid 3-4 cm);
    foot=None turns that off, foot=(ball_fwd, ankle_h, toe_h) in template units sets it.
    0.28: live = liveliness sliders (core/live.py): 1.3, or {"all": 1.1, "arms": 1.5, "trunk":
    1.2, "pelvis": 0.8, "head": 1.0}; api.live_variants tries several in one call.
    0.33: fist=0..1 curls the fingers (see hand_curl); None = 0.6 for a run, 0 for a walk.
    0.37: style="neutral" | "soldier_march" | "heavy_veteran" | "skirmisher" | "exhausted",
    shield_carry="auto" | "side" | "front" | "overhead", midstance_reach (see core/gait.py).
    Returns {"doc", "note", "speed_mps", "import"}."""
    from .core import gait
    arm = _armature(armature)
    m = _map(arm)
    k0, so, al = _arm_fit(arm, m)
    if "foot" not in kw:            # 0.24: the rig's own foot, so its toe does not slide
        kw["foot"] = _foot_fit(arm, m, k0)
    _run_speed(kw, k0)
    if kw.get("stairs"):            # the stairs are real-world sizes: plan them in template units
        kw["stair_rise"] = kw.get("stair_rise", 0.17) / k0
        kw["stair_tread"] = kw.get("stair_tread", 0.29) / k0
    varied = float(kw.get("variation", 0.0) or 0.0) > 0 and int(cycles) > 1
    if varied:
        kw["cycles"] = int(cycles)
    one = gait.make_walk(cycle_s=cycle_s, step_m=step_m, fps=bpy.context.scene.render.fps,
                         in_place=in_place, arm_length=al, shoulder_offset=so, **kw)
    doc = one
    if not in_place and cycles > 1 and not varied:
        n = one["walk"]["frames_per_cycle"]
        stride = 2.0 * one["walk"]["step_m"]
        rise = stride * (one["walk"].get("ground") or {}).get("grade", 0.0)   # 0.23: slopes, stairs
        keys = []
        for c in range(int(cycles)):
            for k in one["keys"][:n] if c < cycles - 1 else one["keys"]:
                k2 = {**k, "frame": k["frame"] + c * n,
                      "p": {nm: [v[0], v[1] - c * stride, v[2] + c * rise] for nm, v in k["p"].items()},
                      "pole": {nm: [v[0], v[1] - c * stride, v[2] + c * rise] for nm, v in k["pole"].items()}}
                keys.append(k2)
        doc = dict(one, keys=keys, frame_range=[1, n * int(cycles) + 1])
        doc["contacts"] = {}
        for e, rr in one["contacts"].items():
            out = []
            for c in range(int(cycles)):
                for a, b in rr:
                    a2, b2 = a + c * n, b + c * n
                    if out and a2 <= out[-1][1] + 1:
                        out[-1][1] = max(out[-1][1], b2)
                    else:
                        out.append([a2, b2])
            doc["contacts"][e] = [r for r in out if r[0] <= n * int(cycles) + 1]
    doc = aj.scale_doc(doc, k0)
    doc["walk"] = dict(one["walk"], speed_mps=round(one["walk"]["speed_mps"] * k0, 4),
                       step_m=round(one["walk"]["step_m"] * k0, 4))
    if one["walk"].get("foot"):          # in metres on this rig
        doc["walk"]["foot"] = [round(v * k0, 4) for v in one["walk"]["foot"]]
    if one["walk"].get("ground"):
        gr = dict(one["walk"]["ground"])
        for f in ("rise", "tread", "rise_signed", "riser_ahead_m", "first_step_y"):
            if f in gr:
                gr[f] = round(gr[f] * k0, 4)
        doc["walk"]["ground"] = gr
    doc["note"] = (doc["note"].split(":", 1)[0] + f": {doc['walk']['speed_mps']:.2f} m/s, step "
                   f"{one['walk']['step_m'] * k0:.2f} m on this rig, " + doc["note"].split(" m, ", 1)[1])
    _secondary(doc, overlap, props, kw.get("load"))
    out = {"doc": doc, "note": doc.get("note"), "speed_mps": doc["walk"]["speed_mps"]}
    if import_anim:
        bpy.context.scene.frame_end = max(bpy.context.scene.frame_end, doc["frame_range"][1])
        out["import"] = import_json(doc, armature=arm.name, frames="keys")
        if doc.get("props"):
            out["props"] = bake_props(arm.name, doc, prop_objects)
        if fist is None:                   # 0.33: running hands close into a loose fist
            fist = 0.6 if doc["walk"].get("running") else 0.0
        if fist:
            out["fingers"] = hand_curl(arm.name, fist, frames=tuple(doc["frame_range"]))
            doc["walk"]["fist"] = fist
    return out


def walk_transition(armature=None, kind="start", angle=90.0, in_place=True, import_anim=True,
                    overlap=0.0, props=False, prop_objects=None, fist=None, **kw):
    """0.22: a gait transition fitted to this rig (core/transitions.py): kind "start" (from
    standing into the walk: weight shift onto the right leg, then three steps), "stop" (two
    steps, feet together, pelvis settles), "turn" (angle degrees, + = left: head first, chest
    next, the body leans into the turn). The walk settings (cycle_s, step_m, gait="brisk",
    speed, load, ...) are the same as api.walk's, and the transition joins that walk at its
    first frame: start ends on it, stop begins on it, turn begins and ends on it.
    in_place=True: doc["root"] holds [x, y, yaw_deg] per key for the root motion (scaled to
    this rig); False: the world path. 0.38: kind "change" with to={"gait": ...} goes from this
    gait to that one (halves=4 half cycles); turns work on combat_run and charge too (they
    keep turn_radius metres and bank into it); a run's start and stop: api.locomotion.
    Returns {"doc", "note", "import"}."""
    from .core import transitions
    arm = _armature(armature)
    m = _map(arm)
    k0, so, al = _arm_fit(arm, m)
    if "foot" not in kw:
        kw["foot"] = _foot_fit(arm, m, k0)
    kw.setdefault("cycle_s", 1.1)
    kw.setdefault("step_m", 0.62)
    _run_speed(kw, k0)
    if kw.get("to"):
        kw["to"] = _run_speed(dict(kw["to"]), k0)
    if kind == "turn":
        kw["turn_radius"] = float(kw.get("turn_radius", 4.0)) / k0
    doc = transitions.make_transition(kind, angle=angle, fps=bpy.context.scene.render.fps,
                                      in_place=in_place, arm_length=al, shoulder_offset=so, **kw)
    doc = _fit_transition_doc(doc, k0)
    if "bank_deg" in doc["transition"]:
        v_, r_ = doc["transition"]["speed_mps"], doc["transition"]["turn_radius_m"]
        doc["transition"]["bank_deg"] = round(math.degrees(math.atan(v_ * v_ / (9.81 * r_))), 1)
    _secondary(doc, overlap, props, kw.get("load"))
    out = {"doc": doc, "note": doc.get("note")}
    if import_anim:
        bpy.context.scene.frame_end = max(bpy.context.scene.frame_end, doc["frame_range"][1])
        out["import"] = import_json(doc, armature=arm.name, frames="keys")
        out["fingers"] = _transition_fist(arm, doc, fist)
        if doc.get("props"):
            out["props"] = bake_props(arm.name, doc, prop_objects)
    return out

def _run_speed(kw, k0, gk="gait", vk="speed"):
    """0.38: an armed run's speed is real m/s on this rig (the template is scaled by k0)."""
    from .core import gait
    if kw.get(gk) in gait.RUN_STYLE:
        lo, hi = gait.RUN_STYLE[kw[gk]]["range"]
        v_ = float(kw.get(vk) or 0.5 * (lo + hi))
        if not lo - 1e-6 <= v_ <= hi + 1e-6:
            raise ValueError(f"{kw[gk]}: speed {lo}-{hi} m/s")
        kw[vk] = v_ / k0
    return kw


def _transition_fist(arm, doc, fist=None):
    """0.38: the hands close as the body breaks into a run (0.6, as api.walk's run) and open
    as it slows to a walk, over the frames of each part of a transition."""
    parts = doc["transition"].get("parts") or [{"frames": list(doc["frame_range"]),
                                                 "running": doc["transition"].get("running")}]
    amt = {}
    for prt in parts:
        r0, r1 = prt.get("running") or [False, False]
        a0 = fist if fist is not None else (0.6 if r0 else 0.0)
        a1 = fist if fist is not None else (0.6 if r1 else 0.0)
        f0, f1 = prt["frames"]
        for f in range(f0, f1 + 1):
            t = (f - f0) / float(max(1, f1 - f0))
            amt[f] = a0 + (a1 - a0) * t * t * (3 - 2 * t)
    if not any(amt.values()):
        return 0
    n = 0
    last = None
    fs = sorted(amt)
    for i, f in enumerate(fs):
        nxt = amt[fs[i + 1]] if i + 1 < len(fs) else None
        if last is None or abs(amt[f] - last) > 1e-4 or nxt is None or abs(nxt - amt[f]) > 1e-4:
            n = hand_curl(arm.name, amt[f], frames=(f,))
            last = amt[f]
    doc["transition"]["fist"] = [round(amt[fs[0]], 3), round(amt[fs[-1]], 3)]
    return n


def _fit_transition_doc(doc, k0):
    root = doc["root"]
    doc = aj.scale_doc(doc, k0)
    doc["root"] = [[round(x * k0, 4), round(y * k0, 4), yaw] for x, y, yaw in root]
    tr_ = doc["transition"]
    for nm in ("speed_mps", "speed_end_mps"):
        if nm in tr_:
            tr_[nm] = round(tr_[nm] * k0, 4)
    tr_["step_lengths_m"] = [round(v * k0, 3) for v in tr_.get("step_lengths_m", [])]
    if tr_.get("foot"):
        tr_["foot"] = [round(v * k0, 4) for v in tr_["foot"]]
    if tr_.get("turn_radius_m"):
        tr_["turn_radius_m"] = round(tr_["turn_radius_m"] * k0, 3)
    return doc


def locomotion(armature=None, frm="stand", to="combat_run", import_anim=True, overlap=0.0,
               props=False, prop_objects=None, speed_from=None, speed_to=None, fist=None, **kw):
    """0.38: one in-place clip from one way of moving to another, fitted to this rig
    (core/transitions.make_locomotion): frm / to = "stand" | "walk" | "brisk" | "jog" |
    "combat_run" | "charge". stand -> run starts into a brisk walk and runs on from it;
    run -> stand brakes over two steps with the pelvis low, then stops; walk <-> combat_run and
    combat_run -> charge change over two steps (halves=4 half cycles). The first frame equals
    the first gait's api.walk frame 1, the last the second's. kw: the walk settings shared by
    every part (load, shield_carry, weapon_carry, arms, ...). doc["root"]: [x, y, yaw_deg]
    per key; doc["transition"]["parts"]: the frames of each part. Returns {"doc", "note", "import"}."""
    from .core import transitions
    arm = _armature(armature)
    m = _map(arm)
    k0, so, al = _arm_fit(arm, m)
    if "foot" not in kw:
        kw["foot"] = _foot_fit(arm, m, k0)
    kw.setdefault("cycle_s", 1.1)
    kw.setdefault("step_m", 0.62)
    sp = {"a": frm, "va": speed_from, "b": to, "vb": speed_to}
    _run_speed(sp, k0, "a", "va")
    _run_speed(sp, k0, "b", "vb")
    doc = transitions.make_locomotion(frm, to, fps=bpy.context.scene.render.fps, speed_from=sp["va"],
                                      speed_to=sp["vb"], arm_length=al, shoulder_offset=so, **kw)
    doc = _fit_transition_doc(doc, k0)
    _secondary(doc, overlap, props, kw.get("load"))
    out = {"doc": doc, "note": doc.get("note")}
    if import_anim:
        bpy.context.scene.frame_end = max(bpy.context.scene.frame_end, doc["frame_range"][1])
        out["import"] = import_json(doc, armature=arm.name, frames="keys")
        out["fingers"] = _transition_fist(arm, doc, fist)
        if doc.get("props"):
            out["props"] = bake_props(arm.name, doc, prop_objects)
    return out


def _secondary(doc, overlap, props, kit):
    from .core import secondary
    if overlap:
        secondary.overlap(doc, float(overlap))
    if props:
        secondary.props(doc, kit=kit)
    return doc


def bake_props(armature, doc, objects=None):
    """0.20: key doc["props"] (core/secondary.props) onto objects parented to the armature:
    your own (objects={"shield": "MyShield", "scabbard": "Vagina"}) or new empties named
    CL_<prop>. Returns {prop: object name}."""
    arm = _armature(armature)
    objects = objects or {}
    out = {}
    for name, pr in (doc.get("props") or {}).items():
        on = objects.get(name)
        ob = bpy.data.objects.get(on) if on else bpy.data.objects.get("CL_" + name)
        if ob is None:
            ob = bpy.data.objects.new(on or "CL_" + name, None)
            ob.empty_display_type = "ARROWS"
            ob.empty_display_size = 0.15
            bpy.context.scene.collection.objects.link(ob)
        ob.parent = arm
        ob.parent_type = "OBJECT"
        ob.matrix_parent_inverse.identity()
        ob.rotation_mode = "QUATERNION"
        if ob.animation_data:
            ob.animation_data_clear()
        for k, t in zip(doc["keys"], pr["track"]):
            f = int(k["frame"])
            ob.location = t["p"]
            ob.rotation_quaternion = t["q"]
            ob.keyframe_insert("location", frame=f)
            ob.keyframe_insert("rotation_quaternion", frame=f)
        out[name] = ob.name
    return out


def grab(obj, armature=None, side="L", **kw):
    """0.36: put a prop's handle in the fist and keep it there (cascadeur_lite/grip.py):
    grip="auto" | "cursor" | "origin", follow="hand" | "object" (the prop's own keyed or
    baked motion turns the wrist), frames=(a, b) (default the whole clip: the prop is
    parented to an empty CL_grip_<prop> on the hand bone; a range bakes keys instead),
    curl=0.92 closes the fingers, align=True lays the handle across the palm.
    Returns {"object", "bone", "socket", "grip_local", "fist_err_mm", "wrist_deg_max", ...}."""
    from . import grip
    return grip.grab(obj, armature=armature, side=side, **kw)


def release(obj, keep="motion", frames=None):
    """0.36: let a held prop go: keep="motion" (keys its world motion, unparented),
    "original" (its keys from before grab), "frame" (stays where it is now, no keys)."""
    from . import grip
    return grip.release(obj, keep=keep, frames=frames)


def paired_finisher(attacker, victim, weapon, shield=None, template="shield_bash_throat_thrust",
                    target_bone=None, penetration_m=None, hold_frames=16,
                    victim_end="kneel_then_ragdoll", export_dir=None, hitstop=3, pull_margin=0.03):
    """0.41: one paired finisher in one call (finisher.paired). template: "chest_impale_kickoff",
    "shield_bash_throat_thrust", "hamstring_slash_back_thrust" (finisher.TEMPLATES) or a dict
    {"phases": compose_clip phases, "entry": frame, "bash"/"slash": frame, "kneel_at": frame,
    "target", "penetration_m", "events": {name: frame}}. The attacker's clip is built from the
    phases with the weapon (R) and the shield (L) in the fists; the victim lives in a guard, takes
    the bash or the slash (an "add" flinch, a step back), is stood by fit_pair where the thrust
    lands; the arm leads the point the last centimetres so it enters through target_bone
    ("chest" | "stomach" | "neck" | "shoulder_L" | "head") to penetration_m; both freeze for
    hitstop frames, the victim kneels while the hand rides his bone (the blade stays in the wound
    for hold_frames), the blade comes out straight back along itself (a rail on the victim's bone,
    grip.slide), the victim goes to the ragdoll (blend 6, pin 4) and the attacker ends in his guard.
    victim_end: "kneel" | "ragdoll" | "kneel_then_ragdoll". export_dir: attacker.glb, victim.glb,
    sync_meta.json ({sync_distance_m, victim_offset_m, victim_yaw_deg, events, hitstop_frames,
    duration_s}). Returns the info (fit, entry miss/depth, hold drift, pull, sync_meta)."""
    from . import finisher
    return finisher.paired(attacker, victim, weapon, shield=shield, template=template,
                           target_bone=target_bone, penetration_m=penetration_m,
                           hold_frames=hold_frames, victim_end=victim_end, export_dir=export_dir,
                           hitstop=hitstop, pull_margin=pull_margin)


def slide_grip(prop, scabbard_or_axis, armature=None, frames=None, hand="R", clear_margin=0.02,
               axis="Z", blend=None):
    """0.40: draw a blade (or slide a shaft) along a rail: until the tip is clear_margin past the
    scabbard's mouth the prop moves only along the scabbard's axis (no cut through its wall
    or the thigh), then eases into where the clip's hand takes it; the hand rides the prop
    (arm IK). scabbard_or_axis: the scabbard object (axis= its own axis out of the mouth,
    "Z" by default) or {"a", "b"} world points (out of the mouth from a to b). frames: default
    the range of the prop's baked grab (compose_clip grips do that).
    Returns {"frames", "exit_frame", "travel_m", "lateral_mm_max", "fist_err_mm"}."""
    from . import grip
    return grip.slide(prop, scabbard_or_axis, armature=armature, side=hand, frames=frames,
                      clear_margin=clear_margin, axis=axis, blend=blend)


def two_hand_grip(prop, armature=None, primary="R", secondary="L", offset_m=None, frames=None,
                  curl=0.92, mode="shaft", draw_to=None, release_frame=None):
    """0.40: both hands on one weapon or tool. The primary hand holds it (api.grab, if it does
    not yet), the secondary fist goes onto the prop's long axis offset_m from the primary grip
    (None: where that hand is on the first frame) on every frame, the shaft across its palm.
    mode="bow_draw": the primary hand holds the bow, the secondary takes the string at the
    grip (or offset_m along the axis), pulls it to draw_to (a world point, a bone such as the
    head, or an object) and opens its fingers on release_frame.
    At full stretch (a thrust) the shaft slides through the secondary hand: its fist stays on
    the axis at the nearest point the arm reaches.
    Returns {"frames", "offset_m", "fist_err_mm", "axis_err_mm", "release_frame", "slid_frames"}."""
    from . import grip
    return grip.two_hand(prop, armature=armature, primary=primary, secondary=secondary,
                         offset_m=offset_m, frames=frames, curl=curl,
                         release_frame=release_frame, secondary_slide=(mode == "bow_draw"),
                         draw_to=draw_to)


def breathing_stance(armature=None, style="ease", seconds=8.0, intensity=1.0, pose="guard",
                     library=None, import_anim=True, load=None, body_kg=70.0, exertion=None,
                     overlap=0.0, props=False, prop_objects=None, spring=1.0, live=None):
    """0.17: a standing stance that breathes and loops (core/gait.py make_breath). style
    "ease": at ease, weight on the right leg, two slow breaths per loop; "guard": the
    library combat pose (`pose`), fast breathing. 0.18: load (a core.load kit) bends the
    trunk under the weight and holds the shield; exertion 0..1 (0 rested, 1 right after a
    forced march) sets the breathing rate from the Pandolf estimate and deepens the breaths.
    0.24: spring=1.0 (0 = the 0.23 stance) puts the legs to work: weight moved from leg to
    leg and held, the pelvis dipping as it moves, knees that keep giving a little (deeper
    with exertion); chest, head and hands follow a moment later.
    Returns {"doc", "note", "import"}."""
    from .core import gait
    arm = _armature(armature)
    m = _map(arm)
    k0, so, al = _arm_fit(arm, m)
    pz = None
    if style == "guard":
        lib = aj.load(library if library is not None else BUNDLED_POSES)
        pz = lib["poses"][pose]
    doc = gait.make_breath(style, seconds=seconds, fps=bpy.context.scene.render.fps, pose=pz,
                           arm_length=al, shoulder_offset=so, intensity=intensity,
                           load=load, body_kg=body_kg, exertion=exertion, spring=spring, live=live)
    doc = aj.scale_doc(doc, k0)
    _secondary(doc, overlap, props, load)
    out = {"doc": doc, "note": doc.get("note")}
    if import_anim:
        bpy.context.scene.frame_end = max(bpy.context.scene.frame_end, doc["frame_range"][1])
        out["import"] = import_json(doc, armature=arm.name, frames="keys")
        if doc.get("props"):
            out["props"] = bake_props(arm.name, doc, prop_objects)
    return out


def _look_point(spec, f):
    """A look target at frame f: [x, y, z], an object name (its origin; for a mesh parented
    to a bone, such as a blade, its far end from the parent bone), "Armature:role" (a
    mapped bone's head), or a callable(frame) -> point."""
    from mathutils import Vector
    if callable(spec):
        return Vector(spec(f))
    if isinstance(spec, (list, tuple)) and len(spec) == 3 and all(isinstance(x, (int, float)) for x in spec):
        return Vector(spec)
    name = str(spec)
    if ":" in name:
        an, role = name.split(":", 1)
        A = bpy.data.objects[an]
        m = _map(A)
        pb = A.pose.bones[m.get(role, role)]
        return A.matrix_world @ pb.head
    ob = bpy.data.objects[name]
    if ob.type == "MESH" and ob.parent is not None and ob.parent_type == "BONE":
        A = ob.parent
        root = A.matrix_world @ A.pose.bones[ob.parent_bone].head
        pts = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
        return max(pts, key=lambda p: (p - root).length)
    return ob.matrix_world.translation.copy()


def _at(table, f, default):
    """Piecewise value: a number, or [(frame, value), ...] linear between, held outside."""
    if table is None:
        return default
    if isinstance(table, (int, float, str)) or callable(table):
        return table
    pts = sorted(table, key=lambda t: t[0])
    if isinstance(pts[0][1], (int, float)):
        if f <= pts[0][0]:
            return pts[0][1]
        for (a, va), (b, vb) in zip(pts, pts[1:]):
            if a <= f <= b:
                return va + (vb - va) * (f - a) / max(1e-6, b - a)
        return pts[-1][1]
    cur = pts[0][1]                      # targets: the last one that has started
    for a, v in pts:
        if f >= a:
            cur = v
    return cur


def look_at(target, armature=None, frames=None, delay=3.0, max_yaw=75.0, max_up=35.0,
            max_down=55.0, weight=1.0, insert_keys=True):
    """0.15: the head follows a target, like a fighter watching the other one.
    target: a point spec (see _look_point) or [(from_frame, spec), ...] to switch targets.
    The look lags the target by about `delay` frames (eyes and head catch up, they do not
    snap), and is held inside the neck's limits relative to the chest (yaw left/right,
    up, down). weight: 0..1, or [(frame, w), ...] to fade the look in or out (a fallen body
    stops looking). Run it after everything else that moves the body. Keys the head bone
    every frame. Returns {"frames", "clamped": frames where the neck limit held the look}."""
    import math as _m
    from mathutils import Vector
    arm = _armature(armature)
    m = _map(arm)
    head = arm.pose.bones.get(m.get("head", ""))
    chest = arm.pose.bones.get(m.get("chest", ""))
    if head is None or chest is None:
        raise ValueError("look_at needs mapped head and chest bones")
    sc = bpy.context.scene
    if frames is None:
        act = arm.animation_data.action if arm.animation_data else None
        frames = (int(act.frame_range[0]), int(act.frame_range[1])) if act else (sc.frame_start, sc.frame_end)
    fc, uc = animio._orient_refs(arm, chest, "head")
    a = 1.0 - _m.exp(-1.0 / max(0.3, float(delay)))
    s = None
    clamped = []
    for f in range(int(frames[0]), int(frames[1]) + 1):
        sc.frame_set(f)
        bpy.context.view_layer.update()
        H = arm.matrix_world @ head.head
        spec = _at(target, f, target) if isinstance(target, list) and target and isinstance(target[0], (list, tuple)) and len(target[0]) == 2 and not isinstance(target[0][0], float) else target
        d = (_look_point(spec, f) - H)
        if d.length < 1e-4:
            continue
        Rc = (arm.matrix_world @ chest.matrix).to_3x3().normalized()
        F = (Rc @ fc).normalized()
        U = (Rc @ uc).normalized()
        Rt = F.cross(U)
        x, y, z = d.dot(F), d.dot(Rt), d.dot(U)
        yaw = _m.degrees(_m.atan2(y, x))
        pit = _m.degrees(_m.atan2(z, _m.hypot(x, y)))
        yc = max(-max_yaw, min(max_yaw, yaw))
        pc = max(-max_down, min(max_up, pit))
        if abs(yc - yaw) > 0.5 or abs(pc - pit) > 0.5:
            clamped.append(f)
        yr, pr = _m.radians(yc), _m.radians(pc)
        want = (F * (_m.cos(pr) * _m.cos(yr)) + Rt * (_m.cos(pr) * _m.sin(yr)) + U * _m.sin(pr)).normalized()
        s = want if s is None else (s + (want - s) * a).normalized()
        w = float(_at(weight, f, 1.0))
        if w > 1e-3:
            animio.orient_bone(arm, m, "head", s, U, w)
            bpy.context.view_layer.update()
        if insert_keys:
            animio._key(head, f)
    return {"frames": [int(frames[0]), int(frames[1])], "clamped": clamped}


def strike_from_stance(kind="thrust", preroll=30, pose="guard", armature=None, library=None,
                       blend=8, step_tol=0.12, step_frames=10, seed=3, import_anim=True,
                       keep_rear=None, **kw):
    """0.30: a strike that starts from the living combat stance: `preroll` frames of
    combat idle in `pose`, then strike(kind, **kw), joined at the closest pose with a real
    step if the feet differ (core/stance.lead_in). kind may also be a strike doc. The
    phases and the impact event move with the strike. Returns {doc, info, phases, import}.
    0.31: step="windup" (a strike keyword) steps in on the wind-up; then the rear foot stays
    where the stance has it (keep_rear, on by default for it) so the feet do not step twice."""
    if keep_rear is None:
        keep_rear = kw.get("step") == "windup"
    from .core import stance
    arm = _armature(armature)
    m = _map(arm)
    if isinstance(kind, str):
        b = strike(kind, frame=1, armature=arm.name, import_anim=False, **kw)["doc"]
    else:
        b = aj.load(kind)
    lib = aj.load(library if library is not None else BUNDLED_POSES)
    doc, info = stance.lead_in(b, lib["poses"][pose], frames=int(preroll),
                               fps=bpy.context.scene.render.fps,
                               leg_length=animio.leg_length(arm, m), blend=blend,
                               step_tol=step_tol, step_frames=step_frames, seed=seed,
                               keep_rear=bool(keep_rear))
    out = {"doc": doc, "info": info, "phases": doc.get("phases")}
    if import_anim:
        out["import"] = import_json(doc, armature=arm.name, frames="keys")
    return out


def kneel(armature=None, start=None, frames=22, **kw):
    """0.30: the fighter sinks to his knees from his pose at `start` (finisher.kneel): rear
    knee to the floor, that foot onto its toes, front foot planted, pelvis over the rear
    knee, back rounds, head drops. Keys every frame of the span on the current action.
    kw: knee_height, toe_pitch, lean, head_drop, settle_back, end_hold. Returns the info."""
    from . import finisher
    arm = _armature(armature)
    if start is None:
        start = bpy.context.scene.frame_current
    return finisher.kneel(arm, _map(arm), int(start), frames=int(frames), **kw)


def hold_weapon(armature=None, victim=None, start=None, frames=24, bone="chest",
                hand="hand_R", pull=6, **kw):
    """0.30: the weapon sticks in the victim (finisher.hold_weapon): from `start` the
    attacker's hand rides the victim's bone for `frames` (the rest of his clip moves later),
    his pelvis follows down, then the clip resumes and the hand blends back over `pull`
    frames (the pull-out). victim: an armature name; bone: a role ("chest", "upper_arm_L")
    or a bone name. Returns the info."""
    from . import finisher
    arm = _armature(armature)
    vic = _armature(victim)
    vm = _map(vic)
    b = vm.get(bone, bone)
    if b not in vic.pose.bones:
        raise ValueError(f"no bone {bone!r} on {vic.name}")
    if start is None:
        start = bpy.context.scene.frame_current
    return finisher.hold_weapon(arm, _map(arm), int(start), int(frames), vic, b, hand=hand,
                                pull=int(pull), **kw)


def combat_idle(armature=None, frames=(1, 60), pose="guard", library=None, root=(0, 0, 0),
                heading_deg=0.0, attacker=None, react="shield", react_at=None,
                reaction_time=0.2, seed=0, intensity=1.0, import_anim=True, live=None):
    """0.15: a living guard instead of a statue: breathing, weight shifts, knee bounce,
    feet planted on the floor (a foot the library pose leaves hanging is put down and the
    hips lowered so the leg reaches it). attacker: the attacker's doc (a phased strike):
    the fighter answers its wind-up after reaction_time seconds (react "shield": shield
    up and forward, weight back and down; "evade": weight back and aside), or give the
    frame as react_at. Keys every frame. Returns {doc, note, react_at}."""
    from .core import stance
    arm = _armature(armature)
    m = _map(arm)
    lib = aj.load(library if library is not None else BUNDLED_POSES)
    pz = lib["poses"][pose]
    fps = bpy.context.scene.render.fps
    if react_at is None and attacker is not None:
        att = aj.load(attacker)
        ph = att.get("phases") or {}
        if ph.get("anticipation"):
            react_at = int(ph["anticipation"][0]) + int(round(reaction_time * fps))
        else:
            try:
                ev = impact.find_event(att)
                react_at = int(ev["frame"]) - int(round(0.25 * fps))
            except (ValueError, KeyError, StopIteration):
                react_at = None          # no strike in it: just the living guard
    doc = stance.idle_doc(pz, int(frames[0]), int(frames[1]), fps, root, heading_deg,
                          leg_length=animio.leg_length(arm, m), name=f"{pose}_idle",
                          seed=seed, react_at=react_at, react=react, intensity=intensity, live=live)
    out = {"doc": doc, "note": doc["note"], "react_at": react_at}
    if import_anim:
        out["import"] = import_json(doc, armature=arm.name, frames="keys")
    return out



def combat_move(kind, direction="front", armature=None, in_place=True, pose="guard", library=None,
                seed=0, import_anim=True, **kw):
    """0.34: defence, hit reactions and moves in the line (core/defense.py), each from the
    combat guard and back to it (frame 1 and the last frame equal combat_idle's frame 1 with
    the same pose and seed, so the engine blend at both joins can be 1-3 frames).
      kind "block":  direction front | high | left | right (shield)
      kind "parry":  front | high | right (sword)
      kind "hit":    front | back | left | right (a blow from there gets through)
      kind "step":   left | right | back | forward (dist= metres, 0.32 on a 0.9 m leg)
      kind "turn":   left | right (angle= degrees, 90)
    doc["events"][0]["frame"]: the frame the blow lands (block, parry, hit). Steps and turns
    with in_place=True keep the body on the spot: doc["root"] per key and doc["root_end"]
    ([x, y, yaw_deg]) move and turn the character. strength= scales a blow.
    0.35: live= (a number or {"all","arms","trunk","pelvis","head"}) sets how alive the move
    is: the weight, the breath, the hands' and head's lag; give combat_idle the same trunk and
    pelvis for an exact join. variant=1, 2, ...: another take for the next man in the line
    (own pace, delay, reach), same guard at both ends.
    Returns {"doc", "note", "import"}."""
    from .core import defense
    arm = _armature(armature)
    m = _map(arm)
    lib = aj.load(library if library is not None else BUNDLED_POSES)
    doc = defense.make(kind, direction, fps=bpy.context.scene.render.fps, pose=lib["poses"][pose],
                       seed=seed, in_place=in_place, leg_length=animio.leg_length(arm, m), **kw)
    out = {"doc": doc, "note": doc["note"]}
    if import_anim:
        bpy.context.scene.frame_end = max(bpy.context.scene.frame_end, doc["frame_range"][1])
        out["import"] = import_move(doc, arm.name)
    return out


def import_move(doc_or_path, armature=None):
    """0.34: import a combat_move doc (or several chained, see defense.chain): a turned hand
    (the blade of a parry) or head (a hit's whip) is solved at full weight and then eased in
    and out against the guard's own turn of that bone (its rest turn, as combat_idle leaves
    it), so it comes back exactly and nothing of it sticks after the move."""
    doc = _doc(doc_or_path)
    arm = _armature(armature)
    m = _map(arm)
    roles = {r for k in doc["keys"] for r in (k.get("orient") or {})}
    if not roles:
        return import_json(doc, armature=arm.name, frames="keys")
    full = copy.deepcopy(doc)
    for k in full["keys"]:
        for o in (k.get("orient") or {}).values():
            o["w"] = 1.0
    res = import_json(full, armature=arm.name, frames="keys")
    from mathutils import Quaternion
    sc = bpy.context.scene
    for r in roles:
        pb = arm.pose.bones.get(m.get(r) or "")
        if pb is None:
            continue
        got = {}
        for k in doc["keys"]:
            f = int(k["frame"])
            sc.frame_set(f)
            got[f] = (pb.rotation_quaternion.copy(),
                      float(((k.get("orient") or {}).get(r) or {}).get("w", 0.0)))
        pb.rotation_mode = "QUATERNION"
        for f, (q, w) in got.items():
            pb.rotation_quaternion = Quaternion((1, 0, 0, 0)).slerp(q, max(0.0, min(1.0, w)))
            pb.keyframe_insert("rotation_quaternion", frame=f)
    sc.frame_set(doc["frame_range"][0])
    return res


# ------------------------------------------------------------------ 0.39 phase clips

def _compose_anchors(arm, m, anchors, k0, shift=None):
    """Scene anchors -> core/compose.py anchors (root space, 0.9 m leg). A value is a point
    [x, y, z] or an axis {"a", "b"[, "dir"]} in the armature's space (fixed in the world), an
    object's name (its origin), or {"object", "axis": "X" | "-Z" | ..., "length", "dir"}: an axis
    from the object's origin along its own axis. An object parented to the armature (to a bone
    or to anything that is) rides the pelvis: it is taken relative to the hips bone now."""
    from mathutils import Vector
    if not anchors:
        return {}
    Wi = arm.matrix_world.inverted()
    hb = arm.pose.bones[m["hips"]]
    H = hb.head.copy()                              # armature space
    Ri = (hb.matrix.to_3x3() @ hb.bone.matrix_local.to_3x3().inverted()).inverted()
    shift = shift or {}

    def on_rig(ob):
        p = ob.parent
        while p is not None:
            if p == arm:
                return True
            p = p.parent
        return False

    def vec(v):
        return [float(c) / k0 for c in v]
    out = {}
    for name, a in anchors.items():
        if isinstance(a, (list, tuple)) and len(a) == 3:
            out[name] = {"p": vec(a), "rel": "world"}
            continue
        if isinstance(a, dict) and "a" in a:
            out[name] = {"a": vec(a["a"]), "b": vec(a["b"]), "rel": "world"}
            if a.get("dir") is not None:
                out[name]["dir"] = [float(c) for c in a["dir"]]
            continue
        obn = a if isinstance(a, str) else a.get("object")
        ob = bpy.data.objects.get(obn)
        if ob is None:
            raise ValueError(f"anchor {name!r}: no object {obn!r}")
        rel = "hips" if on_rig(ob) else "world"
        org = Wi @ ob.matrix_world.translation
        if rel == "hips":
            # in the pelvis' frame, from the doc's hips point (see compose_clip: the rig's hips
            # bone sits off the doc's hips point by the import's proportion fit and floor lift)
            sh = Vector(shift.get(name, (0.0, 0.0, 0.0)))
            loc = lambda v: Ri @ (v - H) + sh
        else:
            loc = lambda v: v
        d = None
        if not isinstance(a, str) and a.get("axis"):
            ax = a["axis"]
            sg = -1.0 if ax.startswith("-") else 1.0
            col = "XYZ".index(ax.lstrip("-+").upper())
            d = (Wi.to_3x3() @ ob.matrix_world.to_3x3().col[col]).normalized() * sg
        if d is None:
            out[name] = {"p": vec(loc(org)), "rel": rel, "_object": ob.name}
            continue
        L = float(a.get("length", 0.5))
        out[name] = {"a": vec(loc(org)), "b": vec(loc(org + d * L)), "rel": rel, "_object": ob.name}
        if a.get("dir") is not None:
            dd = a["dir"]
            if isinstance(dd, str):
                s2 = -1.0 if dd.startswith("-") else 1.0
                c2 = "XYZ".index(dd.lstrip("-+").upper())
                dd = (Wi.to_3x3() @ ob.matrix_world.to_3x3().col[c2]).normalized() * s2
            out[name]["dir"] = [float(c) for c in dd]
    return out


def _overlap_masked(doc, amount, pinned_frames, ramp=6):
    """secondary.overlap whose offsets fade out on the frames that must stay exact (a hand on a
    socket, the first and the last frame)."""
    from .core import secondary
    import numpy as np
    if amount <= 0:
        return doc
    src = copy.deepcopy(doc)
    secondary.overlap(src, amount)
    f0, f1 = doc["frame_range"]
    pins = sorted(set(list(pinned_frames) + [f0, f1]))
    for k, k2 in zip(doc["keys"], src["keys"]):
        f = int(k["frame"])
        w = 1.0
        for pf in pins:
            x = min(1.0, abs(f - pf) / float(ramp))
            w *= x * x * (3 - 2 * x)
        for n, v in k2["p"].items():
            if n in k["p"] and n != "hips" and not n.startswith("foot"):
                a = np.asarray(k["p"][n], float)
                b = np.asarray(v, float)
                k["p"][n] = [round(float(c), 5) for c in a + (b - a) * w]
    doc.setdefault("secondary", {})["overlap"] = src.get("secondary", {}).get("overlap")
    return doc


def _throw_prop(ob, a, b, fps, floor=0.0, spin=True):
    """After its release on frame a the prop flies on the speed the hand gave it (gravity,
    nose along the flight) until b or until its origin reaches the floor."""
    from mathutils import Matrix, Vector
    sc = bpy.context.scene
    sc.frame_set(a - 1)
    p0 = ob.matrix_world.translation.copy()
    sc.frame_set(a)
    M = ob.matrix_world.copy()
    p1 = M.translation.copy()
    v = (p1 - p0) * fps
    t_, q0, s0 = M.decompose()
    # the prop's long axis (largest bound box extent) as its nose
    bb = [Vector(c) for c in ob.bound_box]
    ext = [max(c[i] for c in bb) - min(c[i] for c in bb) for i in range(3)]
    li = ext.index(max(ext))
    nose = q0.to_matrix().col[li].normalized()
    if nose.dot(v) < 0:
        nose = -nose
    if ob.rotation_mode != "QUATERNION":
        ob.rotation_mode = "QUATERNION"
    landed = None
    p = p1.copy()
    for f in range(a + 1, b + 1):
        t = (f - a) / float(fps)
        g = Vector((0.0, 0.0, -9.81))
        if landed is None:
            p = p1 + v * t + 0.5 * g * t * t
            vel = v + g * t
            if p.z <= floor:
                p.z = floor
                landed = f
            q = nose.rotation_difference(vel.normalized()) @ q0 if spin else q0
            qk = q
        Mw = Matrix.LocRotScale(p, qk, s0)
        if ob.parent:
            Mw = (ob.parent.matrix_world @ ob.matrix_parent_inverse).inverted() @ Mw
        ob.matrix_basis = Mw
        ob.keyframe_insert("location", frame=f)
        ob.keyframe_insert("rotation_quaternion", frame=f)
    return {"speed_mps": round(v.length, 3), "landed_frame": landed}


def compose_clip(phases, armature=None, fps=None, in_place=True, grips=None, overlap=0.0,
                 anchors=None, library=None, name="composed", import_anim=True, fist_off=0.07):
    """0.39: a clip from a few phases (core/compose.py has every key of a phase): poses from the
    library ("guard", "march_halt", ...; "current" = the rig's pose now; {"doc", "frame"} a frame
    of another doc), a hand on a socket or along an axis ("hand_R": {"socket": "scabbard_grip"},
    {"along": ("scabbard_axis", 0.52)}), "look", "orient", "chest_turn_deg", "snap", "step".
    anchors: {name: [x, y, z] | {"a", "b"} | "Object" | {"object", "axis", "length", "dir"}}
    (see _compose_anchors; an object on the rig rides the pelvis).
    grips: [{"object", "hand": "L" | "R", "from", "to", "after": "hold" | "throw", "blend_in"}]:
    the prop goes into that fist on "from" (api.grab; a range shorter than the clip is baked,
    eased in over blend_in frames, 4 by default when it starts after the clip) and is let go on
    "to" if that is before the end ("throw": it flies on the hand's speed).
    overlap: the hands' and chest's follow-through (core/secondary.py), faded out on the frames
    a hand is pinned and on the clip's ends, so those stay exact.
    Returns {"doc", "note", "import", "grips"}."""
    from .core import compose
    arm = _armature(armature)
    m = _map(arm)
    sc = bpy.context.scene
    fps = int(fps or sc.render.fps)
    k0, so, al = _arm_fit(arm, m)
    lib = aj.load(library if library is not None else BUNDLED_POSES)
    ph = []
    for x in phases:
        x = dict(x)
        if x.get("pose") == "current":
            p, _q, pole = animio._read_frame(arm, m)
            Wi = arm.matrix_world.inverted()
            from mathutils import Vector
            x["pose"] = {"p": {n: list(Wi @ Vector(v)) for n, v in p.items()},
                         "pole": {n: list(Wi @ Vector(v)) for n, v in pole.items()},
                         "space": "rig"}
        ph.append(x)
    act0 = arm.animation_data.action if arm.animation_data else None
    fr0 = sc.frame_current
    an = _compose_anchors(arm, m, anchors, k0)
    hips_anchors = [n for n, v in an.items() if v.get("rel") == "hips"]
    shift = {}
    for attempt in range(4):
        doc = compose.make(ph, fps=fps, library=lib, leg_length=animio.leg_length(arm, m),
                           in_place=in_place, name=name, anchors=an, shoulder=so,
                           arm_length=al, fist_off=fist_off)
        pins = [int(f) for f in doc["compose"]["pinned"]]
        _overlap_masked(doc, overlap, pins)
        out = {"doc": doc, "note": doc["note"]}
        if not import_anim:
            return out
        f0, f1 = doc["frame_range"]
        sc.frame_start = min(sc.frame_start, f0)
        sc.frame_end = max(sc.frame_end, f1)
        out["import"] = import_move(doc, arm.name)
        if not hips_anchors or attempt == 3:
            break
        # an anchor on the pelvis is taken from the rig's hips bone, the doc places it from its
        # own hips point, and the import moves the body off that point (proportion fit, floor
        # lift): measure how far the fist ended from each socket and place the anchors again
        off = _socket_residual(arm, m, ph, an)
        if off is None or max(abs(c) for c in off) < 0.0015:
            break
        sc.frame_set(fr0)
        if arm.animation_data:
            arm.animation_data.action = act0
        bpy.context.view_layer.update()
        for n in hips_anchors:
            shift[n] = [shift.get(n, (0, 0, 0))[i] + off[i] for i in range(3)]
        an = _compose_anchors(arm, m, anchors, k0, shift)
    out["anchor_shift"] = {n: [round(c, 4) for c in v] for n, v in shift.items()}
    out["settled_mm"] = _settle_end(arm, doc, f1, ramp=max(2, int(round(0.2 * fps))))
    out["feet_locked"] = _lock_feet(arm, m, doc, f0, f1)
    out["grips"] = []
    from . import grip as _grip
    for g in grips or []:
        a = int(g.get("from", f0))
        b = int(g.get("to", f1))
        whole = a <= f0 and b >= f1
        kw = dict(side=g.get("hand", "R"), frame=a, follow=g.get("follow", "hand"),
                  curl=g.get("curl", 0.92))
        if whole:
            r = _grip.grab(g["object"], armature=arm.name, **kw)
        else:
            r = _grip.grab(g["object"], armature=arm.name, frames=(a, b),
                           blend_in=int(g.get("blend_in", 4 if a > f0 else 0)), **kw)
        if b < f1 and g.get("after") == "throw":
            r["throw"] = _throw_prop(bpy.data.objects[g["object"]], b, f1, fps,
                                     floor=float(g.get("floor", 0.0)))
        out["grips"].append(r)
    sc.frame_set(f0)
    return out


def _socket_residual(arm, m, phases, an):
    """Mean of (socket object - fist) over the phases that put a hand on a pelvis anchor's
    socket, in the pelvis' frame, in metres of the armature; None when no phase does."""
    import numpy as _np
    from . import grip as _grip
    sc = bpy.context.scene
    hb = arm.pose.bones[m["hips"]]
    R0 = hb.bone.matrix_local.to_3x3().inverted()
    Wi = arm.matrix_world.inverted()
    acc = []
    for x in phases:
        for s in "LR":
            h = x.get("hand_" + s)
            if not isinstance(h, dict) or not h.get("socket"):
                continue
            a = an.get(h["socket"].lstrip("-"))
            if not a or a.get("rel") != "hips" or "_object" not in a:
                continue
            sc.frame_set(int(x["frame"]))
            P, _ = _grip.fist(arm, _grip.hand_bone(arm, s), s)
            T = bpy.data.objects[a["_object"]].matrix_world.translation
            Ri = (hb.matrix.to_3x3() @ R0).inverted()
            acc.append(list(Ri @ (Wi @ T - Wi @ P)))
    if not acc:
        return None
    return [float(c) for c in _np.mean(_np.array(acc), axis=0)]


def _settle_end(arm, doc, f1, ramp=6):
    """0.39: the clip's last frame is solved again from the rest pose, as the pose alone would
    be (the solver carries a foot's turn, a toe roll or a floor turn from frame to frame, so
    after a step the end could sit 1-4 cm off the same pose imported on its own, which
    combat_idle and the other clips start from). The difference eases in over `ramp` frames.
    Returns the largest bone move at the end, in mm."""
    import copy
    from mathutils import Matrix, Quaternion
    sc = bpy.context.scene
    act = arm.animation_data.action if arm.animation_data else None
    if act is None:
        return 0.0
    sc.frame_set(f1)
    clip = {pb.name: pb.matrix_basis.copy() for pb in arm.pose.bones}
    heads0 = {pb.name: pb.head.copy() for pb in arm.pose.bones}
    d = {k: copy.deepcopy(v) for k, v in doc.items()
         if k not in ("keys", "contacts", "events", "root", "root_end", "compose")}
    d["keys"] = [copy.deepcopy(doc["keys"][-1])]
    d["frame_range"] = [f1, f1]
    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()
    fs, fe = sc.frame_start, sc.frame_end
    try:
        import_json(d, armature=arm.name, frames="keys")
        sc.frame_set(f1)
        tgt = {pb.name: pb.matrix_basis.copy() for pb in arm.pose.bones}
        heads1 = {pb.name: pb.head.copy() for pb in arm.pose.bones}
    finally:
        tmp = arm.animation_data.action
        arm.animation_data.action = act
        if tmp is not None and tmp != act:
            bpy.data.actions.remove(tmp)
        sc.frame_start, sc.frame_end = fs, fe
    moved = max((heads1[n] - heads0[n]).length for n in heads0) * 1000.0
    if moved < 0.01:
        sc.frame_set(f1)
        return 0.0
    delta = {}
    for n, Mt in tgt.items():
        lc, qc, _sc = clip[n].decompose()
        lt, qt, _st = Mt.decompose()
        dq = qt @ qc.inverted()
        if (lt - lc).length < 1e-6 and dq.angle < 1e-5:
            continue
        delta[n] = (lt - lc, dq)
    for i in range(ramp + 1):
        f = f1 - ramp + i
        w = 1.0 if i == ramp else (3 * (i / ramp) ** 2 - 2 * (i / ramp) ** 3)
        if f < doc["frame_range"][0] or w <= 0.0:
            continue
        sc.frame_set(f)
        for n, (dl, dq) in delta.items():
            pb = arm.pose.bones[n]
            L, Q, S = pb.matrix_basis.decompose()
            pb.matrix_basis = Matrix.LocRotScale(L + dl * w, Quaternion().slerp(dq, w) @ Q, S)
            animio._key(pb, f)
    bpy.context.view_layer.update()
    sc.frame_set(f1)
    return round(moved, 3)


def _lock_feet(arm, m, doc, f0, f1):
    """0.39: a planted foot keeps one turn over its whole contact (the solver gives a foot under a
    turning pelvis a few degrees of yaw, and the sole then slides about the ankle). The turn
    is the one at the contact's start, or at its end when the contact closes the clip, so the
    clip still ends exactly in its last pose. Returns {"foot_L": [[a, b], ...], ...}."""
    from mathutils import Matrix
    sc = bpy.context.scene
    done = {}
    for s in "LR":
        fb = animio._pb(arm, m, "foot_" + s)
        tb = animio._pb(arm, m, "toe_" + s)
        if fb is None:
            continue
        for a, b in (doc.get("contacts") or {}).get("foot_" + s, []):
            a, b = max(int(math.ceil(a)), f0), min(int(math.floor(b)), f1)
            if b - a < 1:
                continue
            ref = b if b >= f1 else a
            sc.frame_set(ref)
            R = fb.matrix.to_quaternion()
            tbasis = tb.matrix_basis.copy() if tb is not None else None
            for f in range(a, b + 1):
                if f == ref:
                    continue
                sc.frame_set(f)
                M = fb.matrix
                fb.matrix = Matrix.LocRotScale(M.translation, R, M.to_scale())
                bpy.context.view_layer.update()
                animio._key(fb, f)
                if tb is not None:
                    tb.matrix_basis = tbasis
                    animio._key(tb, f)
            done.setdefault("foot_" + s, []).append([a, b])
    return done


def ragdoll_fall(armature=None, start="auto", end=None, settle=1.5, floor=None, share=0.55,
                 blend=0, pin=0):
    """0.15: the end of a fall goes to physics. The animation sets the path and direction;
    from `start` ("auto": the first frame the chest has dropped below `share` of its height)
    rigid bodies take over with the speed the animation gave them, hit the floor and
    settle; the result is keyed every frame up to `end` (default: start + settle seconds,
    and the action is extended if it is shorter). Returns {start, end, rest_frame,
    max_jump_deg, bodies}. 0.28.1: start can be the hit itself: `blend` frames ease the trunk,
    head and arms from the animation into physics (a sagging body, not cut strings) and `pin`
    frames keep the pelvis and legs on the animation, feet on the ground, before they go too."""
    from . import ragdoll as rd
    arm = _armature(armature)
    m = _map(arm)
    sc = bpy.context.scene
    act = arm.animation_data.action if arm.animation_data else None
    a0, a1 = (int(act.frame_range[0]), int(act.frame_range[1])) if act else (sc.frame_start, sc.frame_end)
    if start == "auto":
        start = rd.auto_start(arm, m, (a0, a1), share)
        if start is None:
            raise ValueError("the chest never goes low: no fall to hand to physics (give start)")
    start = int(start)
    if end is None:
        end = start + int(round(settle * sc.render.fps))
    if floor is None:
        p = getattr(sc, "cascadeur_lite", None)
        floor = p.floor_height if p is not None else 0.0
    sc.frame_end = max(sc.frame_end, int(end))
    return rd.ragdoll(arm, m, start, int(end), floor=floor, leg_length=animio.leg_length(arm, m),
                      blend=blend, pin=pin)


def recover(armature=None, from_action=None, to_action=None, place="inplace", from_frame=None,
            to_frame=None, start=1, name=None, export=True, **kw):
    """0.29: a return clip from the end of one action (a strike, a finisher) to the guard of
    another (combat idle, guard stance): first frame = from_action's last frame, last frame
    = to_action's first frame, bone for bone, so the engine blend at both joins can be 1-3
    frames. The feet make real steps (no sliding), the arms and head lead, the pelvis
    follows the steps (recover.py). place "inplace": ends where to_action stands (no root
    motion); "forward": the rear foot stays, the guard ends shifted by doc["recover"]
    ["root_end"]. Actions by name or object. Returns {action, info, doc}."""
    from . import recover as rc
    arm = _armature(armature)
    m = _map(arm)
    get = lambda a: bpy.data.actions[a] if isinstance(a, str) else a
    fa, ta = get(from_action), get(to_action)
    if fa is None or ta is None:
        raise ValueError("give from_action and to_action (names or actions)")
    act, info = rc.make(arm, m, fa, ta, from_frame=from_frame, to_frame=to_frame, place=place,
                        start=int(start), name=name, **kw)
    out = {"action": act.name, "info": info, "doc": None}
    if export:
        doc, _ = animio.export_anim(bpy.context, arm, m, keys="all",
                                    frame_range=tuple(info["frames"]))
        doc["name"] = act.name
        doc["recover"] = info
        doc["note"] = (f"return to guard ({place}): {info['from']} -> {info['to']}, "
                       f"{len(info['steps'])} step(s), {info['frames'][1] - info['frames'][0] + 1} frames")
        out["doc"] = doc
    return out


def live_variants(kind="walk", variants=(0.6, 1.0, 1.4), folder=None, armature=None, **kw):
    """0.28: the same clip at several liveliness settings, for an agent to compare. kind:
    "walk" (api.walk; gait=, load=, slope=, stairs= in kw), "start" | "stop" | "turn"
    (api.walk_transition), "ease" | "guard" (api.breathing_stance), "idle" (api.combat_idle),
    "thrust" | "cut" | "shield_bash" (api.strike). variants: a list of live values (a number
    or a dict, see core/live.py), or a dict of lists such as {"arms": [1, 1.5], "trunk": [1, 2]}
    for every combination. Nothing is imported onto the rig; with folder each doc is saved
    as <kind>_<label>.json. Returns [{"live", "label", "doc", "path"}]."""
    import itertools
    import os
    from .core import live as _live
    if isinstance(variants, dict):
        names = list(variants)
        vs = [dict(zip(names, combo)) for combo in itertools.product(*(variants[n] for n in names))]
    else:
        vs = list(variants)
    out = []
    for v in vs:
        _live.parse(v)                                   # a bad part fails before any work
        if kind == "walk":
            doc = walk(armature, import_anim=False, live=v, **kw)["doc"]
        elif kind in ("start", "stop", "turn"):
            doc = walk_transition(armature, kind=kind, import_anim=False, live=v, **kw)["doc"]
        elif kind in ("ease", "guard"):
            doc = breathing_stance(armature, style=kind, import_anim=False, live=v, **kw)["doc"]
        elif kind == "idle":
            doc = combat_idle(armature, import_anim=False, live=v, **kw)["doc"]
        else:
            doc = strike(kind, armature=armature, import_anim=False, live=v, **kw)["doc"]
        label = (f"{v:g}" if isinstance(v, (int, float))
                 else "_".join(f"{k}{float(x):g}" for k, x in v.items())).replace(".", "p")
        path = None
        if folder:
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, f"{kind}_{label}.json")
            aj.dump(doc, path)
        out.append({"live": v, "label": label, "doc": doc, "path": path})
    return out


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
        if hasattr(anim_utils, "action_ensure_channelbag_for_slot"):     # Blender 5.0+
            return anim_utils.action_ensure_channelbag_for_slot(act, ad.action_slot)
        bag = anim_utils.action_get_channelbag_for_slot(act, ad.action_slot)   # 4.4 / 4.5
        if bag is None:
            if not act.layers:
                act.layers.new("Layer")
            lay = act.layers[0]
            if not lay.strips:
                lay.strips.new(type="KEYFRAME")
            bag = lay.strips[0].channelbag(ad.action_slot, ensure=True)
        return bag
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


def _blade_segment(A, mA, weapon, hand_bone):
    """World (start, tip) of the weapon: from the wrist (the hand bone's head, so the fist
    counts too) to the tip. weapon: an object name (the blade is its longest box axis, the
    tip the end farther from the hand) or {"tip": point spec, "grip": point spec}."""
    from mathutils import Vector
    W = A.matrix_world
    wrist = W @ hand_bone.head
    if isinstance(weapon, dict) and "tip" in weapon:
        tip = _point(A, mA, weapon["tip"])
        return Vector(wrist), Vector(tip)
    name = weapon["object"] if isinstance(weapon, dict) else weapon
    ob = bpy.data.objects.get(name)
    if ob is None:
        raise ValueError(f"no weapon object {name!r}")
    Mw = ob.matrix_world
    bb = [Vector(c) for c in ob.bound_box]
    lo = Vector((min(c.x for c in bb), min(c.y for c in bb), min(c.z for c in bb)))
    hi = Vector((max(c.x for c in bb), max(c.y for c in bb), max(c.z for c in bb)))
    ext = [(Mw.to_3x3() @ Vector([hi[i] - lo[i] if j == i else 0 for j in range(3)])).length
           for i in range(3)]
    i = ext.index(max(ext))
    mid = (lo + hi) / 2
    a, b = mid.copy(), mid.copy()
    a[i], b[i] = lo[i], hi[i]
    a, b = Mw @ a, Mw @ b
    tip = a if (a - wrist).length > (b - wrist).length else b
    return Vector(wrist), Vector(tip)


def _ray_hit(shields, p0, p1):
    """First crossing of the segment p0 -> p1 with any shield mesh: (distance from p0,
    world point, world normal facing p0, object name) or None."""
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get()
    seg = p1 - p0
    if seg.length < 1e-6:
        return None
    best = None
    for name in shields:
        ob = bpy.data.objects.get(name)
        if ob is None:
            raise ValueError(f"no shield object {name!r}")
        tree = BVHTree.FromObject(ob, dg)
        Mi = ob.matrix_world.inverted()
        o = Mi @ p0
        d = Mi @ p1 - o
        hit = tree.ray_cast(o, d.normalized(), d.length)
        if hit[0] is None:
            continue
        pw = ob.matrix_world @ hit[0]
        t = (pw - p0).length
        n = (Mi.transposed().to_3x3() @ hit[1]).normalized()
        if n.dot(seg) > 0:
            n = -n
        if best is None or t < best[0]:
            best = (t, pw, n, ob.name)
    return best


def _shield_hit(shields, p0, p1, arm_pts=()):
    """Where the blade (p0 wrist -> p1 tip) is through a shield: (distance from p0 along
    the blade where it enters, world point, normal facing the attacker, name) or None.
    arm_pts: (shoulder, elbow) world points: a blade that went through whole, wrist and
    forearm too, is found by the arm line crossing the shield, and then measured along
    the blade's own line from behind the shoulder."""
    hit = _ray_hit(shields, p0, p1)
    if hit is not None:
        return hit
    if len(arm_pts) == 2:
        sh, el = arm_pts
        if _ray_hit(shields, sh, el) is None and _ray_hit(shields, el, p0) is None:
            return None
        u = (p1 - p0).normalized()
        back = (p1 - p0).length + (sh - p0).length + 0.3
        o = p1 - u * back
        h = _ray_hit(shields, o, p1)
        if h is not None:
            return (h[0] - (back - (p1 - p0).length), h[1], h[2], h[3])
    return None


def blade_block(attacker, weapon, shield, frames=None, side="R", margin=0.01, release=4,
                mode="auto", iterations=4):
    """0.15: the blade does not go through the shield. Every frame in frames (default the
    scene range) the line wrist -> blade tip is checked against the shield mesh(es); where
    it crosses, the attacker's weapon arm is moved back by two-bone IK (the hand keeps its
    world rotation, so the weapon moves with it unchanged) until the tip rests on the face,
    margin metres off it. Run it after the victim's reaction is in place: the shield's
    own motion (a push back, a parry) is what the blade is checked against.

    weapon: the weapon object (parented to the hand; the blade is its longest box axis,
    the tip the end farther from the wrist) or {"tip": point spec} as in fit_pair.
    shield: an object name or a list of them (the shield, a helmet, anything solid).
    mode: "stop" (a thrust stops: the hand goes back along the blade), "slide" (a cut
    slides off: the hand goes out along the shield's face normal) or "auto" (stop when the
    blade meets the face within 60 degrees of square on, slide otherwise).
    release: frames over which the arm eases back to its own animation after the last
    contact (no snap back). Only the weapon arm's three bones are keyed (every frame of
    the range, so the clip's own keys between are baked).
    Returns {"contact_frames", "first_contact", "max_depth_cm" (before), "left_cm"
    (after, 0 where solved), "unsolved": frames still through it, "per_frame"}."""
    from mathutils import Matrix, Vector
    A = _armature(attacker)
    mA = _map(A)
    sc = bpy.context.scene
    ctx = bpy.context
    shields = [shield] if isinstance(shield, str) else list(shield)
    limb = "arm_" + side
    roles = mapping.LIMBS[limb]
    bones = [A.pose.bones.get(mA.get(r, "")) for r in roles]
    if any(b is None for b in bones):
        raise ValueError(f"{A.name}: no {limb} chain in the bone map")
    up_, lo_, hand = bones
    a, b = (frames if frames else (sc.frame_start, sc.frame_end))
    a, b = int(a), int(b)
    f0 = sc.frame_current
    # bake the arm first: keys every frame, so the fix of one frame does not bend the
    # interpolation of the next
    base = {}
    for f in range(a, b + 1):
        sc.frame_set(f)
        base[f] = [pb.matrix_basis.copy() for pb in bones]
    for f in range(a, b + 1):
        for pb, M in zip(bones, base[f]):
            pb.matrix_basis = M
            solver._key_bone(pb, f)
    W = A.matrix_world
    per, contact, unsolved = [], [], []
    max_depth = 0.0
    D_last, k_since = Vector((0, 0, 0)), None

    def move_hand(D):
        Mh = W @ hand.matrix
        T = Mh.translation + D
        solver.two_bone_ik(ctx, A, up_, lo_, hand, T, 1.0)
        ctx.view_layer.update()
        Mn = W @ hand.matrix
        solver._set_world(A, hand, Matrix.LocRotScale(Mn.translation, Mh.to_quaternion(),
                                                      Mn.to_scale()))
        ctx.view_layer.update()
        return (Mn.translation - Mh.translation)

    for f in range(a, b + 1):
        sc.frame_set(f)
        D = Vector((0, 0, 0))
        p0, p1 = _blade_segment(A, mA, weapon, hand)
        hit = _shield_hit(shields, p0, p1, (W @ up_.head, W @ lo_.head))
        depth0 = 0.0 if hit is None else (p1 - p0).length - hit[0]
        if hit is None and k_since is not None and k_since < release and D_last.length > 1e-6:
            # after the last contact the arm eases back to its own motion; a hand that was
            # held off the shield is never let into it (checked again below)
            w = 1.0 - (k_since + 1) / (release + 1.0)
            D += move_hand(D_last * w)
            p0, p1 = _blade_segment(A, mA, weapon, hand)
            hit = _shield_hit(shields, p0, p1, (W @ up_.head, W @ lo_.head))
        touched = False
        for _ in range(int(iterations)):
            if hit is None:
                break
            t, pw, n, nm = hit
            u = (p1 - p0).normalized()
            rem = (p1 - p0).length - t
            cos = abs(u.dot(n))
            how = mode if mode in ("stop", "slide") else ("stop" if cos > 0.5 else "slide")
            if how == "stop":
                d = -u * (rem + margin / max(cos, 0.2))
            else:
                d = n * (rem * cos + margin)
            if os.environ.get("CL_DEBUG_BLADE"):
                print("BLADE", f, nm, how, "rem", round(rem, 3), "cos", round(cos, 2), "t", round(t, 3),
                      "p0", [round(x, 2) for x in p0], "p1", [round(x, 2) for x in p1],
                      "hit", [round(x, 2) for x in pw], "n", [round(x, 2) for x in n])
            D += move_hand(d)
            touched = True
            p0, p1 = _blade_segment(A, mA, weapon, hand)
            hit = _shield_hit(shields, p0, p1, (W @ up_.head, W @ lo_.head))
        left = 0.0 if hit is None else (p1 - p0).length - hit[0]
        if touched and depth0 > 0.0:
            contact.append(f)
            D_last, k_since = D.copy(), 0
        elif k_since is not None:
            k_since += 1
        if left > 1e-3:
            unsolved.append(f)
        max_depth = max(max_depth, depth0)
        for pb in bones:
            solver._key_bone(pb, f)
        per.append({"frame": f, "depth_cm": round(100 * depth0, 1), "left_cm": round(100 * left, 1),
                    "hand_moved_cm": round(100 * D.length, 1)})
    sc.frame_set(f0)
    return {"contact_frames": contact, "first_contact": contact[0] if contact else None,
            "max_depth_cm": round(100 * max_depth, 1),
            "left_cm": max((p["left_cm"] for p in per), default=0.0),
            "unsolved": unsolved, "per_frame": per}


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


# ---------------------------------------------------------------- 0.42: clearance, tuck, audit

def solve_clearance(armature=None, frames=None, shield=None, weapon=None, own_shield_margin=0.015,
                    self_body_margin=0.02, lane_width_m=0.78, iters=5, feather=3):
    """0.42: finds and softly fixes the fighter's clips with his own kit, frame by frame
    (clearance.solve): hand_L / forearm_L / elbow / thigh against his shield (own_shield_margin),
    hand_R and the weapon against the shield and the body capsules (self_body_margin), elbows and
    the weapon inside the rank's lane (|x| <= lane_width_m / 2 from the hips). Fixes go through the
    arms only (hand moves of at most 12 cm by two-bone IK, elbow turns about the shoulder-hand
    line), so the feet never move. shield / weapon: objects or names; None takes the ones in his
    hands (Take in hand). Returns {"frames", "clips_before", "fixed_frames", "max_hand_shift_mm",
    "elbow_turn_deg_max", "radii", "self_clips": [the clips left]}."""
    from . import clearance
    r = clearance.solve(armature, frames, shield, weapon, own_shield_margin=own_shield_margin,
                        self_body_margin=self_body_margin, lane_width_m=lane_width_m,
                        iters=iters, feather=feather)
    r.pop("clips_before_list", None)
    return r


def check_clearance(armature=None, frames=None, shield=None, weapon=None, **kw):
    """0.42: the clips only, nothing changed: [{frame, part, against, depth_mm, mover}]."""
    from . import clearance
    return clearance.check(armature, frames, shield, weapon, **kw)


def tuck_under_cloth(body_mesh, cloth_meshes, shrink=0.55, margin_m=0.012, falloff_m=0.04,
                     armature=None, only=None):
    """0.42: VAT-safe tuck of the skin hidden under the tunic / armour (clearance.tuck_under_cloth).
    Vertices of body_mesh covered by cloth_meshes in the rest pose are pulled toward their bone's
    axis (by shrink of the way, kept margin_m inside the cloth), open skin (knees, shins, neck,
    arms) stays put with a falloff_m blend. Only positions change: the vertex count and order,
    UVs, colours and weights stay byte for byte. cloth_meshes: objects, or {"object", "indices"}
    / {"object", "vertex_group"} for cloth that lives in the body's own mesh; only: the vertex
    indices that may move (None: all). Returns {"vertices", "covered", "moved", "max_shift_mm",
    "same_count"}."""
    from . import clearance
    return clearance.tuck_under_cloth(body_mesh, cloth_meshes, shrink=shrink, margin_m=margin_m,
                                      falloff_m=falloff_m, armature=armature, only=only)


def preview_audit(out_dir, armature=None, frames=None, cameras=("right_34", "front_lane"),
                  speeds=None, shield=None, weapon=None, lane_width_m=0.78, root_speed=None,
                  tiles=8, cols=4, render=True):
    """0.42: one headless call: a checkered floor (0.5 m), light, storyboards PNG (no video) from
    each camera ("right_34", "front_lane" with the lane lines; with speeds a third sheet with the
    in-place cycle carried at each speed side by side) and the numbers in out_dir/audit.json:
    foot_slip_max_mm, floor_penetration_max_mm, loop_pos_delta_mm, loop_rot_delta_deg,
    max_knee_lock_deg, lane_width_max_m, self_clips, lanes [{speed_mps, foot_slip_max_mm}].
    root_speed: the speed an in-place cycle is meant for (api.walk's speed_mps)."""
    from . import preview
    return preview.preview_audit(out_dir, armature, frames, cameras=cameras, speeds=speeds,
                                 shield=shield, weapon=weapon, lane_width_m=lane_width_m,
                                 root_speed=root_speed, tiles=tiles, cols=cols, render=render)


# ---------------------------------------------------------------- game pack (v0.43)
def check_game_clip(clip_glb, body_glb, kind, props=None, guard_glb=None, step=1, accept=None,
                    contact=None, mark_failed=False):
    """The pack's acceptance check on one exported clip (gamepack.check_clip): floor by the sole,
    props seated by the game's formula not in the body, joint-limit lint proxy, seam, length,
    contact/release, extras and name. mark_failed: a failing clip is renamed <name>.FAILED.glb
    so nothing broken reaches the pack. Returns the report ({"ok", "fails", ...})."""
    from . import gamepack
    rep = gamepack.check_clip(clip_glb, body_glb, kind, props=props, guard_glb=guard_glb, step=step,
                              accept=accept, contact=contact)
    if mark_failed and not rep["ok"] and clip_glb.endswith(".glb"):
        dst = clip_glb[:-4] + ".FAILED.glb"
        os.replace(clip_glb, dst)
        rep["moved_to"] = dst
    return rep


def game_meta(clip_glb, clip_id, seconds, once, move=0.0, release=None, label="", out_glb=None, prefix="male"):
    """The glTF extras the game reads on the animation (seconds, once, move, release, label) and
    its name <prefix>/<clip_id>."""
    from . import gamepack
    gamepack.set_meta(clip_glb, out_glb or clip_glb, clip_id, seconds, once, move=move, release=release,
                      label=label, prefix=prefix)
    return out_glb or clip_glb


def game_prop_xf(item, aabb_min, aabb_max):
    """props.gd's seat of a prop model in its socket bone (glTF axes), 4x4 numpy."""
    from . import gamepack
    return gamepack.prop_xf(item, aabb_min, aabb_max)
