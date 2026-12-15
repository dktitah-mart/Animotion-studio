"""0.29: a clip that brings a fighter from the end of one action back to a guard.

After a strike (or a finisher) the game has to get the fighter back into the combat
stance so the next clip (idle, walk, the next strike) starts from a known pose. A long
engine crossfade from a lunge into the guard slides the feet and sinks the knees. This
builds the return as its own short clip, on the rig's own bones:

  * the first frame IS the last frame of the "from" action and the last frame IS the
    first frame of the "to" action (bone for bone), so both joins are seamless and the
    engine blend can be 1-3 frames;
  * the body blends pose to pose with overlap: the head and the arms (weapon and shield
    back on the line) lead, the pelvis and trunk follow the steps;
  * the feet do not slide: each foot stays planted, then makes a real step (lift, arc,
    land) to its guard spot, solved with two-bone IK; the pelvis leans over the standing
    foot while the other one swings.

place="inplace": both feet step back to the guard spot of the "to" clip (front foot first,
then the rear one if it has to move), so the fighter ends exactly where the "to" clip
stands: no root motion, the clip works in an engine that keeps the character node still.
place="forward": the rear foot stays where it is and only the front foot steps; the guard
ends shifted forward by the lunge (doc["recover"]["root_end"], metres, root space) - for
an engine that moves the node by root motion.
"""
import math

import bpy
from mathutils import Matrix, Vector

from . import animio, solver


def _smooth(t):
    t = min(1.0, max(0.0, t))
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)


def _sample(arm, act, frame):
    """{bone: matrix_basis} of the action at the frame. Bones the action does not key are
    at rest (as the glTF export and an engine play the clip), not left over from before."""
    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    ad = arm.animation_data or arm.animation_data_create()
    ad.action = act
    sc = bpy.context.scene
    sc.frame_set(int(frame))
    bpy.context.view_layer.update()
    return {pb.name: pb.matrix_basis.copy() for pb in arm.pose.bones}


def _apply(arm, basis):
    for pb in arm.pose.bones:
        if pb.name in basis:
            pb.matrix_basis = basis[pb.name]
    bpy.context.view_layer.update()


def _under(pb, roots):
    while pb is not None:
        if pb.name in roots:
            return True
        pb = pb.parent
    return False


def _groups(arm, m):
    """bone -> "arm" | "head" | "leg" | "trunk" (props on the hand go with the arm)."""
    arms = set()
    for s in "LR":
        c, up = animio._clavicle(arm, m, s)
        for b in (c, up):
            if b is not None:
                arms.add(b.name)
    heads = {m[r] for r in ("neck", "head") if m.get(r) in arm.pose.bones}
    legs = {m[r] for r in ("thigh_L", "thigh_R") if m.get(r) in arm.pose.bones}
    out = {}
    for pb in arm.pose.bones:
        if _under(pb, arms):
            out[pb.name] = "arm"
        elif _under(pb, heads):
            out[pb.name] = "head"
        elif _under(pb, legs):
            out[pb.name] = "leg"
        else:
            out[pb.name] = "trunk"
    return out


def _blend(a, b, w):
    la, ra, sa = a.decompose()
    lb, rb, sb = b.decompose()
    return Matrix.LocRotScale(la.lerp(lb, w), ra.slerp(rb, w), sa.lerp(sb, w))


def _key_all(arm, f):
    for pb in arm.pose.bones:
        pb.keyframe_insert("location", frame=f, group=pb.name)
        if pb.rotation_mode == "QUATERNION":
            pb.keyframe_insert("rotation_quaternion", frame=f, group=pb.name)
        elif pb.rotation_mode == "AXIS_ANGLE":
            pb.keyframe_insert("rotation_axis_angle", frame=f, group=pb.name)
        else:
            pb.keyframe_insert("rotation_euler", frame=f, group=pb.name)
        pb.keyframe_insert("scale", frame=f, group=pb.name)


def make(arm, m, from_action, to_action, from_frame=None, to_frame=None, place="inplace",
         start=1, name=None, settle=6, lift=None, sway=0.025, lead=None):
    """Build the return clip on `arm` as a new action. Returns (action, info).
    from_frame: frame of from_action to start from (default: its last frame);
    to_frame: frame of to_action to end on (default: its first frame).
    lift: step height in metres (default from the step length); sway: the pelvis moves
    this far over the standing foot while the other swings; lead: frames the arms and
    head finish ahead of the trunk (default about a third of the clip)."""
    if place not in ("inplace", "forward"):
        raise ValueError('place must be "inplace" or "forward"')
    W = arm.matrix_world
    Wi = W.inverted()
    fa = int(from_frame if from_frame is not None else round(from_action.frame_range[1]))
    ta = int(to_frame if to_frame is not None else round(to_action.frame_range[0]))
    A = _sample(arm, from_action, fa)
    B = _sample(arm, to_action, ta)
    feet = {s: arm.pose.bones[m["foot_" + s]] for s in "LR"}
    legs = {s: (arm.pose.bones[m["thigh_" + s]], arm.pose.bones[m["shin_" + s]], feet[s])
            for s in "LR"}
    hips = arm.pose.bones[m["hips"]]

    def foot_state(basis):
        _apply(arm, basis)
        return {s: (W @ feet[s].head, (W @ feet[s].matrix).to_quaternion()) for s in "LR"}

    FA = foot_state(A)
    FB = foot_state(B)
    # root space: -Y forward. The rear foot is the one further back (+Y) at the start.
    to_root = lambda v: Wi.to_3x3() @ v
    rear = max("LR", key=lambda s: to_root(FA[s][0]).y)
    front = "L" if rear == "R" else "R"
    shift = Vector((0, 0, 0))
    if place == "forward":
        shift = FA[rear][0] - FB[rear][0]
        shift.z = 0.0
        _apply(arm, B)
        Hw = W @ hips.matrix
        Hw.translation += shift
        animio._set_world(arm, hips, Hw)
        bpy.context.view_layer.update()
        B = {pb.name: pb.matrix_basis.copy() for pb in arm.pose.bones}
        FB = foot_state(B)

    # ---- the step plan: front foot first, then the rear one if it has to move
    plan = []
    t0 = 4                                       # weight goes onto the rear leg first
    for s in (front, rear):
        d = (FB[s][0] - FA[s][0])
        D = math.hypot(d.x, d.y)
        if D < 0.02 and abs(d.z) < 0.02:
            continue
        n = int(round(min(14, max(8, 8 + 12 * D))))
        h = lift if lift is not None else min(0.09, 0.035 + 0.08 * D)
        plan.append({"foot": s, "lift": t0, "land": t0 + n, "dist": round(D, 4),
                     "height": round(h, 4)})
        t0 = t0 + n - 1                          # next foot lifts as this one lands
    body_end = (plan[-1]["land"] if plan else 10) + 3
    N = body_end + int(settle)                   # clip length in frames - 1
    lead = int(round(N / 3.0)) if lead is None else int(lead)

    grp = _groups(arm, m)
    sc = bpy.context.scene
    act = bpy.data.actions.new(name or f"{from_action.name}_to_{to_action.name}")
    act.use_fake_user = True
    ad = arm.animation_data
    ad.action = act
    W_body = lambda i: _smooth(i / float(body_end))
    W_lead = lambda i: _smooth(i / float(max(4, N - lead)))
    W_head = lambda i: _smooth(i / float(max(4, N - lead - 2)))

    def foot_at(s, i):
        """(world ankle, world rotation, in the air) of foot s at clip frame i."""
        st = next((p for p in plan if p["foot"] == s), None)
        (pa, qa), (pb_, qb) = FA[s], FB[s]
        if st is None or i <= st["lift"]:
            return (pa if st is not None else pa.lerp(pb_, W_body(i))), \
                (qa if st is not None else qa.slerp(qb, W_body(i))), False
        if i >= st["land"]:
            return pb_, qb, False
        u = (i - st["lift"]) / float(st["land"] - st["lift"])
        e = _smooth(u)
        p = pa.lerp(pb_, e)
        p = p + Vector((0, 0, st["height"] * math.sin(math.pi * u) ** 2))   # no vertical pop at lift-off
        return p, qa.slerp(qb, e), True

    slide = {s: 0.0 for s in "LR"}
    for i in range(N + 1):
        f = start + i
        sc.frame_set(f)
        basis = {}
        for pb in arm.pose.bones:
            g = grp[pb.name]
            w = W_lead(i) if g == "arm" else W_head(i) if g == "head" else W_body(i)
            basis[pb.name] = _blend(A[pb.name], B[pb.name], w)
        _apply(arm, basis)
        # pelvis over the standing foot while the other one swings
        air = [p for p in plan if p["lift"] < i < p["land"]]
        if air and sway > 0:
            st = air[0]
            u = (i - st["lift"]) / float(st["land"] - st["lift"])
            stand = rear if st["foot"] == front else front
            cur_stand = foot_at(stand, i)[0]
            Hw = W @ hips.matrix
            to = cur_stand - Hw.translation
            to.z = 0.0
            if to.length > 1e-6:
                Hw.translation += to.normalized() * min(sway, to.length) * math.sin(math.pi * u) ** 2
                animio._set_world(arm, hips, Hw)
                bpy.context.view_layer.update()
        for s in "LR":
            up, lo, en = legs[s]
            p, q, _ = foot_at(s, i)
            solver.two_bone_ik(bpy.context, arm, up, lo, en, p, 1.0, soft=True)
            bpy.context.view_layer.update()
            Mw = W @ en.matrix
            animio._set_world(arm, en, Matrix.LocRotScale(Mw.translation, q, Mw.to_scale()))
            bpy.context.view_layer.update()
        if i in (0, N):                          # the joins are the two poses exactly
            _apply(arm, A if i == 0 else B)
        for s in "LR":
            p, _, inair = foot_at(s, i)
            if not inair:
                slide[s] = max(slide[s], ((W @ feet[s].head) - p).length)
        _key_all(arm, f)
    act.frame_range = (start, start + N)
    act.use_frame_range = True
    info = {"from": from_action.name, "from_frame": fa, "to": to_action.name, "to_frame": ta,
            "place": place, "frames": [start, start + N], "steps": plan,
            "front": front, "rear": rear,
            "root_end": [round(v, 4) for v in to_root(shift)],
            "foot_error_m": {s: round(v, 4) for s, v in slide.items()}}
    return act, info
