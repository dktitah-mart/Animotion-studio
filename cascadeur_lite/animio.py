"""Blender side of the JSON format: FK keys <-> 6 control points.

export_anim: samples the armature and writes a "cascadeur-lite/anim"
dict (keys at the action's own key frames, every frame, or a chosen
number of keys picked by core.animjson.reduce_keys).
import_anim: poses the armature from the JSON with analytic two-bone IK
(knee/elbow toward the "pole" points) and writes plain FK keys, at the
key frames only or on every frame.
"""
import math
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from . import solver
from .core import animjson as aj
from .core import contacts as ccontacts
from .mapping import LIMBS

END_OF = {"leg_L": "foot_L", "leg_R": "foot_R", "arm_L": "hand_L", "arm_R": "hand_R"}
MARK = "CLJ "


def _pb(arm, m, role):
    name = m.get(role)
    return arm.pose.bones.get(name) if name else None


def _clavicle(arm, m, side):
    """(clavicle, upper arm) when the arm hangs off its own clavicle bone,
    else (None, upper arm). The shoulder point is the upper arm's head."""
    up = _pb(arm, m, "upper_arm_" + side)
    if up is None or up.parent is None:
        return None, up
    body = {m.get(r) for r in ("chest", "spine", "neck", "hips")}
    return (None if up.parent.name in body else up.parent), up


def _world(arm, pb):
    return arm.matrix_world @ pb.matrix


def _set_world(arm, pb, Mw):
    pb.matrix = arm.matrix_world.inverted() @ Mw


GRIP_TILT = 25.0     # the handle runs across the palm from the heel to the index base


def grip_axes(arm, pb, side):
    """Hand-local axes of a fist grip: (fist, thumb, back, blade). fist: the bone's own Y
    (wrist -> knuckles); thumb: across the knuckles from the little finger to the index
    (from the finger bones when the rig has them, else the bone's X); back: the back of
    the hand; blade: where a sword held in a hammer grip points (out of the thumb side,
    tilted GRIP_TILT degrees toward the knuckles)."""
    k = Vector((0, 1, 0))
    t = None
    kids = list(pb.bone.children_recursive)
    ix = next((b for b in kids if "index" in b.name.lower() and b.parent == pb.bone), None) \
        or next((b for b in kids if "index" in b.name.lower()), None)
    pk = next((b for b in kids if "pinky" in b.name.lower() and b.parent == pb.bone), None) \
        or next((b for b in kids if ("pinky" in b.name.lower() or "little" in b.name.lower())), None)
    if ix is not None and pk is not None:
        Ri = pb.bone.matrix_local.inverted()
        t = (Ri @ ix.head_local) - (Ri @ pk.head_local)
        t = t - k * t.dot(k)
        t = t.normalized() if t.length > 1e-5 else None
    if t is None:
        t = Vector((1, 0, 0)) if side == "L" else Vector((-1, 0, 0))
    back = k.cross(t) if side == "R" else t.cross(k)
    a = math.radians(GRIP_TILT)
    blade = (t * math.cos(a) + k * math.sin(a)).normalized()
    return k, t, back.normalized(), blade


def _orient_refs(arm, pb, role, ref="fist"):
    """Bone-local reference axes (fwd, up) for "orient". head: the face (the character's
    rest forward, -Y of the armature) and up. hand, ref "fist": the knuckles (the bone's Y)
    and the back of the hand. hand, ref "blade": a sword held in a hammer grip (see
    grip_axes) and the back of the hand. hand, ref "palm" (0.39): the palm's normal and the
    knuckles."""
    if role == "head":
        Rr = (arm.matrix_world @ pb.bone.matrix_local).to_3x3()
        Ri = Rr.inverted()
        A = arm.matrix_world.to_3x3()
        f = (Ri @ (A @ Vector((0, -1, 0)))).normalized()
        u = Ri @ (A @ Vector((0, 0, 1))).normalized()
    else:
        k, t, back, blade = grip_axes(arm, pb, role[-1])
        if ref == "palm":                 # 0.39: the open palm (a signal, a hand on a shoulder)
            f, u = -back, k
        else:
            f = blade if ref == "blade" else k
            u = back
    u = (u - f * u.dot(f))
    if u.length < 1e-4:
        u = Vector((1, 0, 0)) - f * f.x
    return f, u.normalized()


def orient_bone(arm, m, role, fwd, up=None, weight=1.0, ref="fist", wrist_limit=70.0):
    """0.15: turn a head or hand bone (role "head", "hand_L", "hand_R") so its reference
    forward points along world fwd and its up as close to world up as it can: the face for
    the head; for a hand, ref "fist" the knuckles and the back of the hand, ref "blade" a
    sword in a hammer grip and the back of the hand (see _orient_refs). up None keeps the
    bone's own roll (a pure swing). weight < 1 blends from the current turn. A hand never
    bends more than wrist_limit degrees off its forearm (the turn is pulled back toward the
    forearm, the twist is kept). Returns the pose bone."""
    pb = _pb(arm, m, role)
    if pb is None:
        return None
    fwd = Vector(fwd).normalized()
    Mw = _world(arm, pb)
    R0 = Mw.to_3x3().normalized()
    f_ref, u_ref = _orient_refs(arm, pb, role, ref)
    if up is None:
        cur = (R0 @ f_ref).normalized()
        Rn = cur.rotation_difference(fwd).to_matrix() @ R0
    else:
        u = Vector(up)
        u = u - fwd * u.dot(fwd)
        if u.length < 1e-4:
            u = (R0 @ u_ref) - fwd * (R0 @ u_ref).dot(fwd)
        u.normalize()
        L = Matrix((f_ref, u_ref, f_ref.cross(u_ref))).transposed()
        D = Matrix((fwd, u, fwd.cross(u))).transposed()
        Rn = D @ L.transposed()
    q0 = R0.to_quaternion()
    q = q0.slerp(Rn.to_quaternion(), max(0.0, min(1.0, float(weight))))
    if role != "head" and wrist_limit and pb.parent is not None:
        fa = (arm.matrix_world.to_3x3() @ (pb.parent.matrix.to_3x3() @ Vector((0, 1, 0)))).normalized()
        kn = (q.to_matrix() @ Vector((0, 1, 0))).normalized()
        ang = math.degrees(kn.angle(fa, 0.0))
        if ang > wrist_limit:
            ax = kn.cross(fa)
            if ax.length > 1e-6:
                from mathutils import Quaternion
                q = Quaternion(ax.normalized(), math.radians(ang - wrist_limit)) @ q
    _set_world(arm, pb, Matrix.LocRotScale(Mw.translation, q, Mw.to_scale()))
    return pb


def leg_length(arm, m):
    b = arm.data.bones
    n = [m.get("thigh_L"), m.get("shin_L")]
    if not all(x and x in b for x in n):
        return None
    return float(sum(b[x].length for x in n) * max(arm.matrix_world.to_scale()))


def proportions(arm, m):
    """{"hip_drop", "ankle_height", "arm_length"} of the rest pose, in metres (see aj.adapt_proportions)."""
    W = arm.matrix_world
    b = arm.data.bones
    out = {}
    top = next((m[r] for r in ("chest", "spine", "neck", "head") if m.get(r) in b), None)
    if m.get("hips") in b and top and all(m.get(r) in b for r in ("thigh_L", "thigh_R")):
        H = W @ b[m["hips"]].head_local
        u = (W @ b[top].head_local) - H
        if u.length > 1e-6:
            u.normalize()
            J = ((W @ b[m["thigh_L"]].head_local) + (W @ b[m["thigh_R"]].head_local)) * 0.5
            out["hip_drop"] = round(float((J - H).dot(u)), 5)
    hs = [solver.rest_ankle_height(arm, arm.pose.bones[m[f]]) for f in ("foot_L", "foot_R")
          if m.get(f) in arm.pose.bones]
    if hs:
        out["ankle_height"] = round(float(np.mean(hs)), 5)
    # shoulder to wrist along the arm (upper arm + forearm), for the hit reaction's arm paths
    al = []
    for sd in ("L", "R"):
        r = [m.get(f"{x}_{sd}") for x in ("upper_arm", "forearm", "hand")]
        if all(n in b for n in r):
            pts = [W @ b[n].head_local for n in r]
            al.append((pts[1] - pts[0]).length + (pts[2] - pts[1]).length)
    if al:
        out["arm_length"] = round(float(np.mean(al)), 5)
    return out


def rest_quats(arm, m, names):
    """World rotation of each role's bone in the rest pose."""
    W = arm.matrix_world
    out = {}
    for n in names:
        pb = _pb(arm, m, n)
        if pb is not None:
            out[n] = (W @ pb.bone.matrix_local).to_quaternion()
    return out


def q_to_rest(dense_q, rest):
    """World rotations -> rotations relative to the rest pose (q_pose = q_rel @ q_rest).
    The same q_rel on another rig turns its bone the same way from its own rest pose, so
    rigs with other bone rolls or axes (MetaHuman, Mixamo, SOMA) get the same foot."""
    out = {}
    for n, qq in dense_q.items():
        if n not in rest:
            continue
        Ri = rest[n].inverted()
        a = np.array([list(Quaternion(v) @ Ri) for v in qq])
        for i in range(1, len(a)):
            if np.dot(a[i], a[i - 1]) < 0:
                a[i] = -a[i]
        out[n] = a
    return out


def q_from_rest(doc, arm, m):
    """Doc with "q_space": "rest" -> world rotations for this armature (in place)."""
    if doc.get("q_space") != "rest":
        return doc
    rest = rest_quats(arm, m, aj.POINTS)
    for k in doc["keys"]:
        Q = k.get("q")
        if not Q:
            continue
        k["q"] = {n: [round(float(x), 6) for x in (Quaternion(v) @ rest[n])]
                  for n, v in Q.items() if n in rest}
    doc["q_space"] = "world"
    return doc


# ------------------------------------------------------------------ export

def _read_frame(arm, m):
    W = arm.matrix_world
    p, q, pole = {}, {}, {}
    for name in aj.POINTS:
        if name.startswith("shoulder_"):
            clav, up = _clavicle(arm, m, name[-1])
            if clav is not None:
                p[name] = list(W @ up.head)
            continue
        pb = _pb(arm, m, name)
        if pb is None:
            continue
        Mw = W @ pb.matrix
        p[name] = list(Mw.translation)
        qq = Mw.to_quaternion()
        q[name] = [qq.w, qq.x, qq.y, qq.z]
    for limb, roles in LIMBS.items():
        pb = _pb(arm, m, roles[1])
        if pb is not None:
            pole[limb] = list(W @ pb.head)
    return p, q, pole


def _action_key_frames(arm, a, b):
    ad = arm.animation_data
    if not ad or not ad.action:
        return []
    out = set()
    for fc in _fcurves(ad):
        for kp in fc.keyframe_points:
            f = int(round(kp.co[0]))
            if a <= f <= b:
                out.add(f)
    return sorted(out)


def _fcurves(ad):
    act = ad.action
    fcs = getattr(act, "fcurves", None)
    if fcs is not None and len(fcs):
        return list(fcs)
    out = []   # Blender 4.4+ layered actions
    for layer in getattr(act, "layers", []):
        for strip in layer.strips:
            for bag in getattr(strip, "channelbags", []):
                out.extend(bag.fcurves)
    return out


def export_anim(context, arm, m, keys="action", n_keys=None, tol=None,
                include_q=True, contacts=True, frame_range=None, peaks=True):
    """keys: "action" (the action's own key frames), "all" (every frame)
    or "auto" (pick n_keys keys, or as few as keep the error under tol m).
    Returns (doc, info)."""
    scene = context.scene
    a, b = frame_range or (scene.frame_start, scene.frame_end)
    fps = scene.render.fps / scene.render.fps_base
    frames = list(range(a, b + 1))
    dense = {"frames": np.array(frames, float), "p": {}, "q": {}, "pole": {}}
    for i, f in enumerate(frames):
        scene.frame_set(f)
        p, q, pole = _read_frame(arm, m)
        for field, src in (("p", p), ("q", q), ("pole", pole)):
            for n, v in src.items():
                dense[field].setdefault(n, np.zeros((len(frames), 4 if field == "q" else 3)))[i] = v
    if not include_q:
        dense["q"] = {}
    # rotations are stored relative to this rig's rest pose ("q_space": "rest"): world
    # rotations carry the bone's own axes, and on a rig with other bone rolls (0.6 on
    # mh_roman_3) the feet turned and came up 7-8 cm short
    dense["q"] = q_to_rest(dense["q"], rest_quats(arm, m, list(dense["q"])))
    doc = aj.new_doc(fps=round(fps, 4), frame_range=(a, b), leg_length=leg_length(arm, m),
                     name=arm.name)
    if dense["q"]:
        doc["q_space"] = "rest"
    doc.setdefault("rig", {})["armature"] = arm.name
    doc["rig"]["bones"] = {r: m[r] for r in aj.POINTS if r in m}
    doc["rig"].update(proportions(arm, m))
    doc["keys"] = [aj.key_from_dense(dense, i) for i in range(len(frames))]
    info = {"contacts_from": None}
    if contacts:
        try:
            s = solver.Settings(scene)
            s.frame_start, s.frame_end = a, b
            an = solver.analyze(context, arm, m, s)
            fr = an["frames"]
            doc["contacts"] = {e: [[fr[s_], fr[e_]] for s_, e_ in ccontacts.intervals(c)]
                               for e, c in an["contacts"].items()}
            info["contacts_from"] = an.get("hint_src") or "detected"
        except Exception as exc:   # export still works without contacts
            info["contacts_error"] = str(exc)
    doc["events"] = read_events(scene, a, b)
    if keys == "all":
        pass
    elif keys == "auto":
        doc, rinfo = aj.reduce_keys(doc, n_keys, tol, peaks)
        info.update(rinfo)
    else:
        kf = set(_action_key_frames(arm, a, b)) | {a, b}
        doc["keys"] = [k for k in doc["keys"] if k["frame"] in kf]
    info["keys"] = len(doc["keys"])
    scene.frame_set(a)
    return doc, info


def read_events(scene, a, b):
    out = []
    for mk in scene.timeline_markers:
        if mk.name.startswith(MARK) and a <= mk.frame <= b:
            body = mk.name[len(MARK):]
            typ, _, point = body.partition(":")
            ev = {"frame": mk.frame, "type": typ}
            if point:
                ev["point"] = point
            out.append(ev)
    return sorted(out, key=lambda e: e["frame"])


# ------------------------------------------------------------------ import

def _forward(arm, hips):
    """World forward of the character (rest faces -Y), flattened."""
    # 0.15: rest faces -Y in the armature's own space; the object's own turn is applied
    # once (it was cancelled before, so a turned armature got its forward from the
    # unturned one: a fall on a character turned 180 degrees bent its knees backwards)
    R = (arm.matrix_world @ hips.matrix).to_3x3() @ hips.bone.matrix_local.to_3x3().inverted()
    f = R @ Vector((0, -1, 0))
    f.z = 0
    return f.normalized() if f.length > 1e-6 else Vector((0, -1, 0))


KNEE_BACK_DOT = -0.25   # 0.15: a leg pole this far behind the pelvis is a knee bent backwards
_KNEE_FIXES = []        # (limb, frame) of each pole turned to the front, for reports


def _knee_front(arm, hips, limb, H, T, pole):
    """0.15: a knee cannot bend backwards. A key's leg pole that puts the knee behind the
    pelvis (its forward, in 3D, so a lying body works too), or on the hip-ankle line (no
    bend direction at all), is mirrored to the front across that line; the knee and the
    foot then turned 180 degrees and spun through the frames between keys (gladius_thrust's
    rear leg: toe pointing back, the foot swinging to hip height in between)."""
    if pole is None or hips is None or not limb.startswith("leg"):
        return pole
    # 0.15: rest faces -Y in the armature's own space; the object's own turn is applied
    # once (it was cancelled before, so a turned armature got its forward from the
    # unturned one: a fall on a character turned 180 degrees bent its knees backwards)
    R = (arm.matrix_world @ hips.matrix).to_3x3() @ hips.bone.matrix_local.to_3x3().inverted()
    fw = (R @ Vector((0, -1, 0))).normalized()
    a = T - H
    if a.length < 1e-6:
        return pole
    a_ = a.normalized()
    v = pole - H
    along = a_ * v.dot(a_)
    pp = v - along
    n = pp.length
    if n < 0.03:
        f2 = fw - a_ * fw.dot(a_)
        if f2.length < 1e-6:
            return pole
        out = H + along + f2.normalized() * 0.5
    elif pp.dot(fw) / n < KNEE_BACK_DOT:
        out = H + along - pp
    else:
        return pole
    _KNEE_FIXES.append((limb, bpy.context.scene.frame_current))
    import os as _os
    if _os.environ.get("CL_DEBUG_KNEE"):
        print("KNEEFIX", arm.name, limb, bpy.context.scene.frame_current, "online" if n < 0.03 else "back",
              round(n, 3), round(pp.dot(fw) / n, 2) if n > 1e-9 else None)
    return out


def _default_pole(limb, H, T, fwd):
    mid = (H + T) * 0.5
    if limb.startswith("leg"):
        return mid + fwd * 0.5
    return mid - fwd * 0.4 + Vector((0, 0, -0.2))


def _key(pb, f):
    solver._key_bone(pb, f)


FLOOR_MARGIN = 0.03   # knees and elbows keep this far above the floor (joint radius)
CLAV_REACH_DEG = 12.0  # 0.14: a hand out of reach of a shorter arm turns the clavicle up to this
CLAV_REACH_GAP = 0.06  # only for a hand this close to reach: a proportion gap, not a far target
_CLAV_REACH = 0.0      # the limit while import_anim runs a doc made on a longer-armed rig
_SPINE_REST = None     # 0.27: the doc's "spine_rest" offsets while import_anim runs it
_ARM_BEND_MIN = None   # 0.27: the doc's "arm_bend_min" (degrees) while import_anim runs it
_TOE_ROLL = False       # 0.25: set by import_anim for docs with "toe_roll" (walks, transitions)
TOE_ROLL_MAX = 60.0    # degrees the toes may bend up at push-off
TOE_LIFT = 1.0         # 0.37: share of the heel rise the toes add on top (see _toe_roll)


def _toe_roll(context, arm, m, side, floor):
    """0.25: the toes bend up at the toe joint while the heel rises, so they stay on the floor
    and the foot rolls over the ball (they turned with the foot before and dug into the floor,
    and the floor fix then took back half the heel rise). Full bend while the toe joint is
    down at the floor, none from 5.5 cm above its rest height (the swing). The toe bone is
    set back to rest first, so nothing carries over from the frame before."""
    toe, foot = _pb(arm, m, "toe_" + side), _pb(arm, m, "foot_" + side)
    if toe is None or foot is None:
        return None
    if toe.rotation_mode == "QUATERNION":
        toe.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
    elif toe.rotation_mode == "AXIS_ANGLE":
        toe.rotation_axis_angle = (0.0, 0.0, 1.0, 0.0)
    else:
        toe.rotation_euler = (0.0, 0.0, 0.0)
    context.view_layer.update()
    W = arm.matrix_world
    rb, fb = toe.bone, foot.bone
    rv = (W @ rb.tail_local) - (W @ rb.head_local)
    if rv.length < 1e-6:
        return toe
    want = math.asin(max(-1.0, min(1.0, rv.z / rv.length)))
    h_rest = (W @ rb.head_local).z - (W @ fb.head_local).z + solver.rest_ankle_height(arm, foot)
    H = W @ toe.head
    v = (W @ toe.tail) - H
    if v.length < 1e-6:
        return toe
    x = ((H.z - (floor or 0.0)) - h_rest - 0.015) / 0.04
    w = 1.0 if x <= 0 else 0.0 if x >= 1 else 1.0 - x * x * (3 - 2 * x)
    cur = math.asin(max(-1.0, min(1.0, v.z / v.length)))
    if w <= 0.0 or cur >= want:
        return toe
    axis = v.cross(Vector((0.0, 0.0, 1.0)))
    if axis.length < 1e-6:
        return toe
    ang = min(want - cur, math.radians(TOE_ROLL_MAX)) * w
    # 0.37: and a little further, by TOE_LIFT of the foot's own heel rise: with the toes only
    # back at their rest angle the skin of the ball (half on the foot, half on the toe bone)
    # folded under the floor by 3 mm and slid 14 mm at push-off on mh_roman_1; lifted this
    # way the pad stays on the floor, still, and the tips rise as the heel does
    fv_ = (W @ foot.tail) - (W @ foot.head)
    fr_ = (W @ fb.tail_local) - (W @ fb.head_local)
    if fv_.length > 1e-6 and fr_.length > 1e-6:
        rise = (math.asin(max(-1.0, min(1.0, fr_.z / fr_.length)))
                - math.asin(max(-1.0, min(1.0, fv_.z / fv_.length))))
        if rise > 0.0:
            ang += TOE_LIFT * rise * w
    solver._rotate_about(arm, toe, H, Quaternion(axis.normalized(), ang))
    context.view_layer.update()
    return toe


def _clavicle_reach(context, arm, clav, up_, lo_, end_, T, lim_deg):
    """0.14: the target rig's arm is shorter than the source's (mh_roman_3 0.515 m against
    SOMA's 0.53-0.55): a straight arm left the hand 1-4 cm short. Turn the clavicle toward
    the hand point just enough for the shoulder joint to make up the gap (at most lim_deg),
    the way a reaching arm lifts its shoulder. Returns the angle in degrees."""
    W = arm.matrix_world
    S, E, H = W @ up_.head, W @ lo_.head, W @ end_.head
    L = ((E - S).length + (H - E).length) * 0.999
    gap = (T - S).length - L
    if gap <= 1e-4 or gap > CLAV_REACH_GAP:
        return 0.0      # in reach, or far out of it for another reason (left as before)
    C = W @ clav.head
    v = S - C
    ax = v.cross(T - C)
    if ax.length < 1e-9 or v.length < 1e-6:
        return 0.0
    ax.normalize()
    def f(a):
        return (T - (C + Quaternion(ax, a) @ v)).length - L
    hi = math.radians(lim_deg)
    if f(hi) >= gap - 1e-4:
        return 0.0
    if f(hi) > 0.0:
        a = hi
    else:
        lo = 0.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if f(mid) > 0.0:
                lo = mid
            else:
                hi = mid
        a = hi
    solver._rotate_about(arm, clav, C, Quaternion(ax, a))
    context.view_layer.update()
    return math.degrees(a)


def _lowest(arm):
    W = arm.matrix_world
    return min((W @ pb.head).z for pb in arm.pose.bones)


KEEP_ZONE = 0.15   # 0.11: a foot or hand this far (m) above FLOOR_MARGIN goes up with the body in full


def _keep_share(h):
    """How much of a floor lift a foot or hand whose tip is h above the floor goes up with
    the body: none on the floor, all from KEEP_ZONE above FLOOR_MARGIN. 0.10 kept a point on
    the floor or lifted it in full at FLOOR_MARGIN, which snapped the arm when the lift and
    the hand height crossed (the elbow bent 45 degrees in one frame)."""
    t = min(max((h - FLOOR_MARGIN) / KEEP_ZONE, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def _lifted(key, dz, keep=()):
    """The key with the body raised by dz. Foot and hand points in `keep` (on the floor)
    stay where they are and the limb reaches down to them; poles go up with the body.
    keep may be a dict {point: share of dz it goes up by}."""
    out = {k: v for k, v in key.items()}
    share = dict(keep) if isinstance(keep, dict) else {e: 0.0 for e in keep}
    if key.get("p"):
        out["p"] = {n: [v[0], v[1], v[2] + dz * share.get(n, 1.0)]
                    for n, v in key["p"].items()}
    if key.get("pole"):
        out["pole"] = {n: [v[0], v[1], v[2] + dz] for n, v in key["pole"].items()}
    return out


def _frame(u, s):
    u = u.normalized()
    s = s - u * s.dot(u)
    if s.length < 1e-6:
        return None
    s.normalize()
    return Matrix((s, u, s.cross(u))).transposed()


def _chest_turn(arm, m, P, C, Hh, tgt):
    """Turn of the chest bone that takes its head joint toward the head point. With both
    shoulder points in the key it also matches the shoulder line, so the upper back keeps
    its twist and the shoulders stay where the clip had them."""
    q = (Hh - C).rotation_difference(tgt - C)
    if "shoulder_L" not in P or "shoulder_R" not in P:
        return q
    W = arm.matrix_world
    sh = []
    for side in ("L", "R"):
        _clav, up = _clavicle(arm, m, side)
        if up is None:
            return q
        sh.append(W @ up.head)
    F0 = _frame(Hh - C, sh[1] - sh[0])
    F1 = _frame(tgt - C, Vector(P["shoulder_R"]) - Vector(P["shoulder_L"]))
    if F0 is None or F1 is None:
        return q
    return (F1 @ F0.transposed()).to_quaternion()


def _chest_share(arm, m, P, C, q):
    """How much of the chest turn q (0..1) to use: the turn carries the shoulders, so it
    is cut back where it would move a shoulder out of reach of its hand point (the hand
    then fell short; the neck takes the rest of the head turn, as before 0.8)."""
    W = arm.matrix_world
    arms = []
    for limb, roles in LIMBS.items():
        if not limb.startswith("arm") or END_OF[limb] not in P:
            continue
        bones = [_pb(arm, m, r) for r in roles]
        if any(b is None for b in bones):
            continue
        a, b, c = (W @ x.head for x in bones)
        T = Vector(P[END_OF[limb]])
        clav, _up = _clavicle(arm, m, limb[-1])
        K = W @ clav.head if clav is not None else a
        Ps = P.get("shoulder_" + limb[-1])
        arms.append((K - C, a - K, None if Ps is None else Vector(Ps), T,
                     0.995 * ((b - a).length + (c - b).length)))

    def shoulder(qt, k, s, ps):
        # where the shoulder joint ends up: carried by the chest, then the clavicle aimed
        # at the shoulder point as apply_pose does next
        K = C + qt @ k
        if ps is None or (ps - K).length < 1e-6:
            return K + qt @ s
        return K + (ps - K).normalized() * s.length

    d0 = [(T - shoulder(Quaternion(), k, s, ps)).length for k, s, ps, T, L in arms]
    for t in (1.0, 0.75, 0.5, 0.25):
        qt = Quaternion().slerp(q, t)
        if all((T - shoulder(qt, k, s, ps)).length <= max(L, d) + 1e-4
               for (k, s, ps, T, L), d in zip(arms, d0)):
            return t
    return 0.0


def apply_pose(context, arm, m, key, frame=None, insert_keys=True, floor=None, _lift=0.0,
               chest_follows_head=False, hold=(), turn=None, min_lift=0.0, soft_arms=None,
               floor_turns=None):
    """Pose the armature from one key ({"p", "q", "pole"}). Returns the
    reach error per effector in metres (0 when the point was reached).
    floor: world height nothing may go under: knees and elbows bend away from
    it, and if a joint is still under it the whole pose is lifted (once).
    chest_follows_head: turn the chest bone with the chest -> head line when the key has
    no chest rotation (set by docs with "chest_follows_head": true, e.g. hit reactions).
    hold: end points ("hand_L", ...) whose limb keeps the FK it has (no IK, no floor fix);
    the bones are still keyed, so an arm holds its shape and moves with the body.
    turn: {"hips": world Quaternion, "foot_L" / "foot_R": rotation relative to the shin}, used
    where the key has no q for that point (import_anim fills it for docs with "follow_torso",
    e.g. a fall).
    min_lift: lift the pose at least this much off the floor (import_anim smooths the floor
    lift over frames with it).
    soft_arms: share of the arm length from which the arms straighten gradually (docs with
    "soft_arms", e.g. a fall; see solver.two_bone_ik reach_soft).
    floor_turns: {lower bone name: radians}, the least floor turn of each knee/elbow
    (import_anim plans it over frames; see solver.two_bone_ik floor_turn)."""
    turn = turn or {}
    if frame is not None:
        context.scene.frame_set(int(frame))
    f = context.scene.frame_current
    W = arm.matrix_world
    P = key.get("p") or {}
    Q = key.get("q") or {}
    POLE = key.get("pole") or {}
    touched = []
    hips = _pb(arm, m, "hips")
    if hips is not None and ("hips" in P or "hips" in Q or "hips" in turn):
        Mw = _world(arm, hips)
        loc = Vector(P["hips"]) if "hips" in P else Mw.translation
        rot = (Quaternion(Q["hips"]) if "hips" in Q
               else Quaternion(turn["hips"]) if "hips" in turn else Mw.to_quaternion())
        _set_world(arm, hips, Matrix.LocRotScale(loc, rot, Mw.to_scale()))
        context.view_layer.update()
        touched.append(hips)
    chest = _pb(arm, m, "chest")
    spine = _pb(arm, m, "spine")
    if (_SPINE_REST and chest is not None and "chest" in P and "hips" in P
            and spine is not None and spine != chest and hips is not None):
        # 0.27: the spine keeps the rig's own rest curve relative to the hips and takes only
        # the doc's turn of the hips -> chest line away from its neutral offset; the shoulder
        # and hand points then move with the chest by where it really is
        spine.matrix_basis = Matrix.Identity(4)
        context.view_layer.update()
        Dh = _world(arm, hips).to_quaternion() @ (W @ hips.bone.matrix_local).to_quaternion().inverted()
        c0 = Dh @ Vector(_SPINE_REST["chest"])
        v = Vector(P["chest"]) - Vector(P["hips"])
        S = W @ spine.head
        if c0.length > 1e-6 and v.length > 1e-6:
            solver._rotate_about(arm, spine, S, c0.rotation_difference(v))
            context.view_layer.update()
        touched.append(spine)
        dC = (W @ chest.head) - Vector(P["chest"])
        if _SPINE_REST.get("lift") and c0.length > 1e-6 and v.length > 1e-6:
            # 0.28: in a stance the breath lifts the chest along the trunk; the rig's spine keeps
            # its length, so the shoulders and hands keep that lift (the trunk breathes, no shrug)
            dC = dC + v.normalized() * (v.length - c0.length) * float(_SPINE_REST["lift"])
        P = dict(P)
        for n in ("shoulder_L", "shoulder_R", "hand_L", "hand_R"):
            if n in P and n not in hold:
                P[n] = list(Vector(P[n]) + dC)
        if POLE:
            POLE = {n: (list(Vector(x) + dC) if n.startswith("arm") else x) for n, x in POLE.items()}
    elif chest is not None and "chest" in P and spine is not None and spine != chest:
        S = W @ spine.head
        C = W @ chest.head
        tgt = Vector(P["chest"])
        if (C - S).length > 1e-6 and (tgt - S).length > 1e-6:
            solver._rotate_about(arm, spine, S, (C - S).rotation_difference(tgt - S))
            context.view_layer.update()
            touched.append(spine)
    head_ = _pb(arm, m, "head")
    if (chest_follows_head and chest is not None and "chest" not in Q and "head" in P
            and head_ is not None and head_ != chest):
        # 0.8: the chest bone turns with the chest -> head line, so a lean of the doc reaches
        # the upper back and the neck keeps its own bend (it took the whole lean before, and
        # a reaction's neck jerked 20-30 degrees a frame)
        C = W @ chest.head
        Hh = W @ head_.head
        tgt = Vector(P["head"])
        if (Hh - C).length > 1e-6 and (tgt - C).length > 1e-6:
            q = _chest_turn(arm, m, P, C, Hh, tgt)
            q = q.slerp(Quaternion(), 1.0 - _chest_share(arm, m, P, C, q))
            solver._rotate_about(arm, chest, C, q)
            context.view_layer.update()
            touched.append(chest)        # keyed even when it barely turns
    if chest is not None and "chest" in Q:
        Mw = _world(arm, chest)
        _set_world(arm, chest, Matrix.LocRotScale(Mw.translation, Quaternion(Q["chest"]),
                                                  Mw.to_scale()))
        context.view_layer.update()
        touched.append(chest)
    head = _pb(arm, m, "head")
    neck = _pb(arm, m, "neck") or chest
    if (_SPINE_REST and "head" in P and "chest" in P and head is not None and neck is not None
            and chest is not None and neck != head and neck != chest):
        # 0.27: the neck keeps its rest bend on the chest and takes only the doc's turn of the
        # chest -> head line away from its neutral offset (a nod, a look)
        neck.matrix_basis = Matrix.Identity(4)
        context.view_layer.update()
        Dc = _world(arm, chest).to_quaternion() @ (W @ chest.bone.matrix_local).to_quaternion().inverted()
        h0 = Dc @ Vector(_SPINE_REST["head"])
        v = Vector(P["head"]) - Vector(P["chest"])
        N = W @ neck.head
        if h0.length > 1e-6 and v.length > 1e-6:
            solver._rotate_about(arm, neck, N, h0.rotation_difference(v))
            context.view_layer.update()
        touched.append(neck)
    elif "head" in P and head is not None and neck is not None and neck != head:
        # aim the neck so the head joint points at the head point (direction only)
        N = W @ neck.head
        Hh = W @ head.head
        tgt = Vector(P["head"])
        if (Hh - N).length > 1e-6 and (tgt - N).length > 1e-6:
            solver._rotate_about(arm, neck, N, (Hh - N).rotation_difference(tgt - N))
            context.view_layer.update()
            touched.append(neck)
    for side in ("L", "R"):
        # aim the clavicle so the shoulder joint goes to the shoulder point
        clav, up = _clavicle(arm, m, side)
        if "shoulder_" + side in P and clav is not None:
            C = W @ clav.head
            S = W @ up.head
            tgt = Vector(P["shoulder_" + side])
            if (S - C).length > 1e-6 and (tgt - C).length > 1e-6:
                solver._rotate_about(arm, clav, C, (S - C).rotation_difference(tgt - C))
                context.view_layer.update()
                touched.append(clav)
    fwd = _forward(arm, hips) if hips is not None else Vector((0, -1, 0))
    reach = {}
    for limb, roles in LIMBS.items():
        end_name = END_OF[limb]
        bones = [_pb(arm, m, r) for r in roles]
        if any(b is None for b in bones):
            continue
        up_, lo_, end_ = bones
        if end_name in hold:
            touched += bones
            continue
        if end_name in P:
            T = Vector(P[end_name])
            H = W @ up_.head
            pole = Vector(POLE[limb]) if limb in POLE else None
            pole = _knee_front(arm, hips, limb, H, T, pole)
            # only with the key's shoulder point: the clavicle is aimed from it anew every
            # frame, so a turn made for one frame does not stay on the next
            if _CLAV_REACH and limb.startswith("arm") and "shoulder_" + limb[-1] in P:
                clav, _u = _clavicle(arm, m, limb[-1])
                if clav is not None and _clavicle_reach(context, arm, clav, up_, lo_, end_, T,
                                                        _CLAV_REACH):
                    touched.append(clav)
            solver.two_bone_ik(context, arm, up_, lo_, end_, T, 1.0, pole=pole,
                               fallback_pole=_default_pole(limb, H, T, fwd),
                               floor=None if floor is None else floor + FLOOR_MARGIN,
                               reach_soft=soft_arms if limb.startswith("arm") else None,
                               floor_turn=(floor_turns or {}).get(lo_.name),
                               bend_min=_ARM_BEND_MIN if limb.startswith("arm") else None)
            reach[end_name] = float(((W @ end_.head) - T).length)
            touched += [up_, lo_]
        if end_name not in Q and end_name in turn:
            # 0.10: a falling body's foot keeps the angle it had to the shin when the fall
            # began (it used to snap flat onto the floor, as if standing, the frame it came
            # near it: 35-95 deg in one frame, the ankle up to 115 deg past its rest angle).
            # A toe that this puts under the floor is turned up by the floor fix below.
            Mw = _world(arm, end_)
            q = _world(arm, lo_).to_quaternion() @ Quaternion(turn[end_name])
            _set_world(arm, end_, Matrix.LocRotScale(Mw.translation, q, Mw.to_scale()))
            context.view_layer.update()
        elif (end_name not in Q and end_name in P and floor is not None
                and limb.startswith("leg")):
            # no foot rotation in the key: a foot down at the floor stands flat (as in the
            # rest pose) instead of keeping whatever turn the bone had before
            if P[end_name][2] < floor + solver.rest_ankle_height(arm, end_) + 0.05:
                solver.set_pitch(context, arm, end_, solver.rest_pitch(arm, end_))
                touched.append(end_)
        if end_name in Q:
            Mw = _world(arm, end_)
            _set_world(arm, end_, Matrix.LocRotScale(Mw.translation, Quaternion(Q[end_name]),
                                                     Mw.to_scale()))
            context.view_layer.update()
        if end_name in P or end_name in Q:
            touched.append(end_)
        if _TOE_ROLL and limb.startswith("leg") and (end_name in P or end_name in Q):
            t_ = _toe_roll(context, arm, m, end_name[-1], floor)
            if t_ is not None:
                touched.append(t_)
    flat_sink, on_floor = 0.0, []
    for role, o in (key.get("orient") or {}).items():
        # 0.15: hand and head turns ({"fwd": [x, y, z], "up": [x, y, z] or absent, "w": 1})
        if role in ("head", "hand_L", "hand_R") and o.get("fwd"):
            pb_ = orient_bone(arm, m, role, o["fwd"], o.get("up"), o.get("w", 1.0),
                              o.get("ref", "fist"), o.get("wrist_limit", 70.0))
            if pb_ is not None:
                context.view_layer.update()
                touched.append(pb_)
    if floor is not None:
        # toes, knees, hands and fingers under the floor are fixed on the limb (the foot or
        # hand turns or rises, the knee or elbow bends away). Only the trunk, or a foot
        # standing flat under the floor (the whole pose sank), lifts the whole pose.
        for limb, roles in LIMBS.items():
            bones = [_pb(arm, m, r) for r in roles]
            if any(b is None for b in bones) or END_OF[limb] in hold:
                continue
            ref = solver.rest_pitch(arm, bones[2]) if limb.startswith("leg") else None
            moved, fs = solver.floor_limb(context, arm, *bones, floor, ref_pitch=ref,
                                          raise_flat=_lift != 0.0)
            if moved:
                touched += bones
            flat_sink = max(flat_sink, fs)
            if fs <= 0.0:
                h_ = solver.limb_tip(arm, bones[2]).z - floor
                if limb.startswith("leg"):
                    # 0.11: a foot whose ankle is down counts as down even when its toe is
                    # turned up (a falling body's foot keeps its angle to a shin that the
                    # knee's floor turn twisted; the toe then pointed up and the whole foot
                    # went up 11 cm with the lifted body and stayed hanging there)
                    h_ = min(h_, (W @ bones[2].head).z - solver.rest_ankle_height(arm, bones[2]) - floor)
                on_floor.append((END_OF[limb], h_))
    if floor is not None and _lift == 0.0:
        dz = max(floor - solver.trunk_low_live(arm, m), flat_sink, min_lift)
        if dz > 0.005:
            # feet and hands down near the floor stay there (a lying body's legs do not
            # hang in the air when the trunk is lifted off the floor)
            keep = ({e: _keep_share(h) for e, h in on_floor if _keep_share(h) < 1.0}
                    if flat_sink <= 0.0 else {})
            r = apply_pose(context, arm, m, _lifted(key, dz, keep), None, insert_keys, floor, dz,
                           chest_follows_head, hold, turn, soft_arms=soft_arms,
                           floor_turns=floor_turns)
            r["_floor_lift"] = dz
            return r
    if insert_keys:
        for pb in dict.fromkeys(touched):
            _key(pb, f)
    return reach


FLOOR_TURN_EASE = 0.1   # 0.11.1: seconds over which a knee/elbow floor turn eases in and out


def import_anim(context, arm, m, doc, frames="keys", write_contacts=True,
                set_range=True, markers=True, new_action=True, retarget=True):
    """frames: "keys" writes FK keys only on the JSON key frames (Blender
    interpolates between them), "all" evaluates the JSON curves on every
    frame (contacts held exactly). Returns a report dict."""
    doc = aj.load(doc)
    problems = aj.validate(doc)
    if problems:
        raise ValueError("; ".join(problems))
    scale = 1.0
    src_leg = (doc.get("rig") or {}).get("leg_length")
    dst_leg = leg_length(arm, m)
    if retarget and src_leg and dst_leg and abs(dst_leg / src_leg - 1) > 0.02:
        scale = dst_leg / src_leg
        doc = aj.scale_doc(doc, scale)
    prop = {}
    if retarget:
        doc, prop = aj.adapt_proportions(doc, proportions(arm, m))
    global _CLAV_REACH, _TOE_ROLL, _SPINE_REST, _ARM_BEND_MIN
    _CLAV_REACH = 0.0
    _TOE_ROLL = bool(doc.get("toe_roll"))
    _SPINE_REST = doc.get("spine_rest") or None
    _ARM_BEND_MIN = doc.get("arm_bend_min") or None
    if retarget:
        src_arm = (doc.get("rig") or {}).get("arm_length")
        dst_arm = proportions(arm, m).get("arm_length")
        if src_arm and dst_arm and float(src_arm) > float(dst_arm) * 1.003:
            _CLAV_REACH = CLAV_REACH_DEG
            prop = dict(prop, arm_short_m=round(float(src_arm) - float(dst_arm), 4))
    doc = q_from_rest(doc, arm, m)
    scene = context.scene
    act0 = arm.animation_data.action if arm.animation_data else None
    if solver.HINGE_PROP not in arm.keys() and act0 is not None:
        # 0.9: learn the knee/elbow hinges from the rig's own animation before it is replaced
        fa, fb = (int(round(x)) for x in act0.frame_range)
        solver.learn_hinges(context, arm, m, list(range(fa, fb + 1, max(1, (fb - fa) // 90))))
    a, b = aj.frame_range(doc)
    if set_range:
        scene.frame_start, scene.frame_end = a, b
        fps = float(doc.get("fps", 30))
        scene.render.fps, scene.render.fps_base = round(fps), round(fps) / fps
    if arm.animation_data is None:
        arm.animation_data_create()
    if new_action:   # never overwrite the user's action; old one stays in the file
        old = arm.animation_data.action
        act = bpy.data.actions.new(doc.get("name") or "CL_json")
        if old is not None:
            act.use_fake_user = False
            old.use_fake_user = True
        arm.animation_data.action = act
        # 0.28: a new clip starts from the rest pose, not from whatever pose the last clip
        # left on the bones (a second stance after another one could lock a knee)
        for pb in arm.pose.bones:
            pb.matrix_basis = Matrix.Identity(4)
        context.view_layer.update()
    if frames == "all":
        dense = aj.evaluate(doc)
        todo = [(int(round(f)), aj.key_from_dense(dense, i)) for i, f in enumerate(dense["frames"])]
        if any(k.get("orient") for k in doc.get("keys") or []):
            for f, k in todo:                 # 0.15: head and hand turns go between keys too
                k["orient"] = aj.orient_at(doc, f)
    else:
        todo = [(int(k["frame"]), k) for k in aj.sorted_keys(doc)]
    worst = {}
    p = getattr(scene, "cascadeur_lite", None)
    floor = p.floor_height if p is not None and getattr(p, "fix_floor", False) else None
    if (doc.get("walk") or {}).get("ground"):
        floor = None        # 0.23: a slope or stairs, the ground is not one level floor
    if floor is not None:
        floor = floor / (scene.unit_settings.scale_length or 1.0)
    lifted = []
    cfh = bool(doc.get("chest_follows_head"))
    held = {e: int(v) for e, v in (doc.get("hold_limbs") or {}).items()}
    ft = doc.get("follow_torso") or None
    ft_ref = None
    turns = {}
    ftlog = {}
    # 0.12: each knee/elbow floor turn stays on the side it took the frame before
    solver.BEND_MEM = {}
    sa_doc = doc.get("soft_arms")
    def _soft_at(f):
        # "soft_arms": a share, or {"from", "share", "ramp"}: eased in from frame "from"
        if not sa_doc:
            return None
        if not isinstance(sa_doc, dict):
            return float(sa_doc)
        t = (f - float(sa_doc.get("from", 0)) + 1) / max(1.0, float(sa_doc.get("ramp", 1)))
        if t <= 0.0:
            return None
        t = min(t, 1.0)
        return 1.0 - (1.0 - float(sa_doc.get("share", 1.0))) * t * t * (3.0 - 2.0 * t)

    for f, k in todo:
        sa = _soft_at(f)
        turn = None
        if ft and f >= int(ft.get("from", 0)):
            P_ = k.get("p") or {}
            if "hips" in P_ and "chest" in P_:
                dvec = Vector(P_["chest"]) - Vector(P_["hips"])
                if ft_ref is None:
                    # the pose as it stands when the reaction starts: what the turn is from
                    context.scene.frame_set(int(f))
                    ft_ref = {"dir": dvec.normalized(), "q": {}, "rel": {}}
                    pb = _pb(arm, m, "hips")
                    if pb is not None:
                        ft_ref["q"]["hips"] = _world(arm, pb).to_quaternion()
                    for limb in ("leg_L", "leg_R"):
                        lo, en = _pb(arm, m, LIMBS[limb][1]), _pb(arm, m, LIMBS[limb][2])
                        if lo is not None and en is not None:
                            ft_ref["rel"][END_OF[limb]] = (_world(arm, lo).to_quaternion().inverted()
                                                           @ _world(arm, en).to_quaternion())
                if dvec.length > 1e-6:
                    full = ft_ref["dir"].rotation_difference(dvec.normalized())
                    sh = float(ft.get("share", 0.8))
                    cap = ft.get("spine_max_deg")
                    if cap is not None and full.angle > 1e-6:
                        # 0.13: the spine's part of the turn is at most this many degrees (a
                        # fall's 20 % of a 90 degree turn bent the lower back 20 degrees past
                        # the pose it had at the hit)
                        sh = max(sh, 1.0 - math.radians(float(cap)) / full.angle)
                    R = Quaternion().slerp(full, min(sh, 1.0))
                    turn = {e: R @ q0 for e, q0 in ft_ref["q"].items()}
                    turn.update(ft_ref["rel"])
        turns[f] = turn
        solver.FLOOR_TURN_LOG = {}
        r = apply_pose(context, arm, m, k, frame=f, floor=floor, chest_follows_head=cfh,
                       hold={e for e, f0 in held.items() if f >= f0}, turn=turn, soft_arms=sa)
        ftlog[f] = solver.FLOOR_TURN_LOG
        if "_floor_lift" in r:
            lifted.append((f, r.pop("_floor_lift")))
        for e, d in r.items():
            if d > worst.get(e, (0, None))[0]:
                worst[e] = (d, f)
    if lifted and frames == "all" and len(todo) > 2:
        # 0.11: the floor lift is eased in and out over a few frames. Each frame lifted the
        # body by just what it needed, so a body coming down onto the floor jumped up and
        # down a few cm from frame to frame (0 - 5 - 0 - 2 cm): the shoulder dropped 7 cm in
        # one frame onto a hand already on the floor and the arm straightened 45 degrees.
        fl = [f for f, _ in todo]
        raw = np.zeros(len(fl))
        pos = {f: i for i, f in enumerate(fl)}
        for f, dz in lifted:
            raw[pos[f]] = dz
        fps_ = float(doc.get("fps", 30))
        sm = solver._smooth_lift(raw, max(2, int(round(0.1 * fps_))))
        lift_at = dict(lifted)
        for (f, k), dz in zip(todo, sm):
            if dz <= raw[pos[f]] + 1e-4:
                continue
            sa = _soft_at(f)
            solver.FLOOR_TURN_LOG = {}
            r = apply_pose(context, arm, m, k, frame=f, floor=floor, chest_follows_head=cfh,
                           hold={e for e, f0 in held.items() if f >= f0}, turn=turns.get(f),
                           min_lift=float(dz), soft_arms=sa)
            ftlog[f] = solver.FLOOR_TURN_LOG
            if "_floor_lift" in r:
                lift_at[f] = r.pop("_floor_lift")
            for e, d in r.items():
                if d > worst.get(e, (0, None))[0]:
                    worst[e] = (d, f)
        lifted = sorted(lift_at.items())
    solver.FLOOR_TURN_LOG = None
    if frames == "all" and len(todo) > 2 and floor is not None:
        # 0.11.1: the floor turn of a knee is eased in and out over a few frames. Each
        # frame turned the bend plane just as far as the floor asked for, so a body that
        # reached the floor fast (a fall forward, the hips 8 cm lower in one frame) twisted
        # its thigh 40 degrees in one frame and swung the knee 17 cm out to the side. The
        # turn now starts a few frames before the knee reaches the floor (a turn larger than
        # needed never puts it under the floor) and is kept a few frames after.
        fl = [f for f, _ in todo]
        fps_ = float(doc.get("fps", 30))
        rr = max(2, int(round(FLOOR_TURN_EASE * fps_)))
        # knees only: the elbows' floor turn is already held small near full reach (0.11),
        # and easing it in early turned the upper arm a few degrees more per frame
        legs = {b.name for limb, roles in LIMBS.items() if limb.startswith("leg")
                for b in [_pb(arm, m, roles[1])] if b is not None}
        names = sorted({n for lg in ftlog.values() for n, v in lg.items()
                        if abs(v) > 1e-4 and n in legs})
        plan = {}
        for n in names:
            raw = np.array([float(ftlog.get(f, {}).get(n, 0.0)) for f in fl])
            sp = solver._smooth_lift(np.maximum(raw, 0.0), rr)
            sn = solver._smooth_lift(np.maximum(-raw, 0.0), rr)
            for i, f in enumerate(fl):
                if raw[i] > 1e-4:
                    want = sp[i]
                elif raw[i] < -1e-4:
                    want = -sn[i]
                else:
                    want = sp[i] if sp[i] >= sn[i] else -sn[i]
                if abs(want) > abs(raw[i]) + np.radians(0.5):
                    plan.setdefault(f, {})[n] = float(want)
        if plan:
            lift_at = dict(lifted)
            for f, k in todo:
                if f not in plan:
                    continue
                # the arms keep what the passes before gave them (held in FK on the same
                # body): only the knees change here
                hold_ = {e for e, f0 in held.items() if f >= f0} | {"hand_L", "hand_R"}
                r = apply_pose(context, arm, m, k, frame=f, floor=floor, chest_follows_head=cfh,
                               hold=hold_, turn=turns.get(f),
                               min_lift=float(lift_at.get(f, 0.0)), soft_arms=_soft_at(f),
                               floor_turns=plan[f])
                if "_floor_lift" in r:
                    lift_at[f] = r.pop("_floor_lift")
                for e, d in r.items():
                    if d > worst.get(e, (0, None))[0]:
                        worst[e] = (d, f)
            lifted = sorted(lift_at.items())
    solver.BEND_MEM = None
    # 0.38: a loop's last key is its first: the bones take the first frame's values exactly
    # (the solver carries a little from frame to frame, 0.02-0.05 mm at a knee)
    if doc.get("loop") and len(todo) > 1:
        (fa, ka), (fb, kb) = todo[0], todo[-1]
        if ka.get("p") == kb.get("p") and ka.get("q") == kb.get("q") and ka.get("pole") == kb.get("pole"):
            for fc in _fcurves(arm.animation_data):
                v = None
                for kp in fc.keyframe_points:
                    if abs(kp.co.x - fa) < 1e-3:
                        v = kp.co.y
                if v is None:
                    continue
                for kp in fc.keyframe_points:
                    if abs(kp.co.x - fb) < 1e-3:
                        dv = v - kp.co.y
                        kp.co.y = v
                        kp.handle_left.y += dv
                        kp.handle_right.y += dv
                fc.update()
    _CLAV_REACH = 0.0
    _TOE_ROLL = False
    _SPINE_REST = None
    _ARM_BEND_MIN = None
    if write_contacts and doc.get("contacts"):
        fr = list(range(a, b + 1))
        masks = aj.contact_masks(doc, fr)
        feet = {e: v for e, v in masks.items() if e.startswith("foot")}
        if feet:
            solver.write_hints(arm, a, feet, doc.get("name", "json") + ".json")
    if markers:
        for mk in [mk for mk in scene.timeline_markers if mk.name.startswith(MARK)]:
            scene.timeline_markers.remove(mk)
        for ev in doc.get("events") or []:
            name = MARK + ev["type"] + (":" + ev["point"] if ev.get("point") else "")
            scene.timeline_markers.new(name, frame=int(ev["frame"]))
    scene.frame_set(a)
    rep_floor = None
    if lifted:
        rep_floor = {"frames": len(lifted), "max_m": round(max(d for _, d in lifted), 4),
                     "span": [lifted[0][0], lifted[-1][0]]}
    return {"frames_written": len(todo), "mode": frames, "scale": round(scale, 4),
            "proportions": prop,
            "floor_lift": rep_floor,
            "unreached": {e: {"m": round(d, 4), "frame": f} for e, (d, f) in worst.items()
                          if d > 0.01}}
