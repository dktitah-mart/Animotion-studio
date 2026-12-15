"""0.30: pieces for finishers that the strike templates and the reactions do not cover.

kneel(): the victim sinks to his knees from whatever pose he has at `start`: the rear knee
goes down to the floor (that foot rolls onto its toes, the ball of the foot stays where it
was), the front foot stays planted and its knee folds forward, the pelvis drops and comes
over the rear knee, the back rounds and the head drops. Every frame is solved on the rig's
own bones (two-bone IK for the legs), so nothing slides; a ragdoll can take over at the end.

hold_weapon(): the weapon sticks in the victim: from `start` the attacker's pose is held
(the clip after it moves later by `frames`), his hand rides the victim's bone (the hand
keeps its place and turn relative to that bone, so the blade stays in the wound), the
attacker's pelvis follows down a little; at the end the clip resumes and the hand is
blended back onto it over `pull` frames: the weapon is pulled out.
"""
import math

import bpy
from mathutils import Matrix, Quaternion, Vector

from . import animio, solver
from .recover import _key_all, _smooth


def _ease_sink(u):
    """Fast at first (the legs give), slow at the end (he settles)."""
    u = min(1.0, max(0.0, u))
    return 1.0 - (1.0 - u) ** 2.2


def _flat(v):
    v = Vector((v.x, v.y, 0.0))
    return v.normalized() if v.length > 1e-6 else Vector((0, -1, 0))


def _toe_point(arm, pb):
    W = arm.matrix_world
    toes = [c for c in pb.children if "toe" in c.name.lower() or "ball" in c.name.lower()]
    return (W @ toes[0].tail) if toes else (W @ pb.tail)


def kneel(arm, m, start, frames=22, knee_height=0.11, toe_pitch=58.0, lean=18.0,
          head_drop=22.0, settle_back=0.04, end_hold=0):
    """Key frames start..start+frames (and end_hold more) on the armature's action.
    Returns info: rear/front leg, hips drop (m), worst foot slide (m)."""
    sc = bpy.context.scene
    W = arm.matrix_world
    sc.frame_set(int(start))
    bpy.context.view_layer.update()
    A = {pb.name: pb.matrix_basis.copy() for pb in arm.pose.bones}
    P = lambda r: arm.pose.bones[m[r]]
    hips = P("hips")
    legs = {s: (P("thigh_" + s), P("shin_" + s), P("foot_" + s)) for s in "LR"}
    H0 = (W @ hips.matrix).copy()
    hj0 = {s: W @ legs[s][0].head for s in "LR"}
    an0 = {s: W @ legs[s][2].head for s in "LR"}
    fr0 = {s: (W @ legs[s][2].matrix).to_quaternion() for s in "LR"}
    toe0 = {s: _toe_point(arm, legs[s][2]) for s in "LR"}
    fwd = _flat(sum(((toe0[s] - an0[s]) for s in "LR"), Vector()))
    lat = fwd.cross(Vector((0, 0, 1))).normalized()          # to the fighter's right
    rear = max("LR", key=lambda s: -(an0[s] - H0.translation).dot(fwd))
    front = "L" if rear == "R" else "R"
    T = (legs[rear][1].head - legs[rear][0].head).length * max(W.to_scale())
    S = (legs[rear][2].head - legs[rear][1].head).length * max(W.to_scale())

    # the rear foot pitches about the ball of the foot: heel up, toes stay on the floor
    def rear_foot(e):
        ang = math.radians(toe_pitch) * e
        R = Quaternion(lat, -ang)                              # heel up
        a = toe0[rear] + R @ (an0[rear] - toe0[rear])
        return a, R @ fr0[rear]

    aE, _ = rear_foot(1.0)
    # rear knee on the floor in front of the rear ankle: the shin lies along the floor
    dz = max(0.0, aE.z - knee_height)
    kE = aE + fwd * math.sqrt(max(1e-6, S * S - dz * dz))
    kE.z = knee_height
    # the rear hip joint over that knee (thigh near vertical, sitting back a little)
    hjE = kE + Vector((0, 0, T * 0.97)) - fwd * settle_back
    HE = H0.translation + (hjE - hj0[rear])
    drop = H0.translation.z - HE.z

    spine = [m[r] for r in ("spine", "spine_1", "chest") if m.get(r) and m[r] in arm.pose.bones]
    neck = [m[r] for r in ("neck", "head") if m.get(r) and m[r] in arm.pose.bones]
    for pb in arm.pose.bones:
        pb.matrix_basis = A[pb.name]
    N = int(frames)
    slide = 0.0
    for i in range(N + int(end_hold) + 1):
        f = int(start) + i
        sc.frame_set(f)
        for pb in arm.pose.bones:
            pb.matrix_basis = A[pb.name]
        bpy.context.view_layer.update()
        e = _ease_sink(i / float(N)) if i <= N else 1.0
        # pelvis: down and over the rear knee, tipping forward a little
        Hw = H0.copy()
        Hw.translation = H0.translation.lerp(HE, e)
        Rl = Quaternion(lat, math.radians(lean * 0.4) * e).to_matrix().to_4x4()
        Hw = Matrix.Translation(Hw.translation) @ Rl @ Matrix.Translation(-Hw.translation) @ Hw
        animio._set_world(arm, hips, Hw)
        bpy.context.view_layer.update()
        # back rounds, head drops (world turns about the body's right axis)
        for names, ang in ((spine, lean * 0.6 / max(1, len(spine))), (neck, head_drop / max(1, len(neck)))):
            for n in names:
                pb = arm.pose.bones[n]
                Mw = W @ pb.matrix
                R = Quaternion(lat, math.radians(ang) * e).to_matrix().to_4x4()
                t = Mw.translation.copy()
                animio._set_world(arm, pb, Matrix.Translation(t) @ R @ Matrix.Translation(-t) @ Mw)
                bpy.context.view_layer.update()
        # legs: the front foot stays planted, the rear one rolls onto its toes
        for s in "LR":
            up, lo, en = legs[s]
            if s == rear:
                a, q = rear_foot(e)
                pole = (W @ lo.head) + fwd * 0.5 - Vector((0, 0, 0.2)) * e
            else:
                a, q = an0[s], fr0[s]
                pole = (W @ lo.head) + fwd * 0.6 + Vector((0, 0, 0.1))
            solver.two_bone_ik(bpy.context, arm, up, lo, en, a, 1.0, pole=pole, soft=True)
            bpy.context.view_layer.update()
            Mw = W @ en.matrix
            animio._set_world(arm, en, Matrix.LocRotScale(Mw.translation, q, Mw.to_scale()))
            bpy.context.view_layer.update()
            want = a
            slide = max(slide, ((W @ en.head) - want).length)
        _key_all(arm, f)
    knee = W @ legs[rear][2].parent.tail if legs[rear][2].parent else None
    return {"start": int(start), "end": int(start) + N + int(end_hold), "rear": rear, "front": front,
            "hips_drop_m": round(drop, 4), "rear_knee_z": round(float((W @ legs[rear][1].head).z), 4),
            "foot_error_m": round(slide, 4)}


def _shift_keys(arm, after, by):
    """Move every key of the armature's action after frame `after` later by `by` frames."""
    for fc in animio._fcurves(arm.animation_data):
        for kp in sorted(fc.keyframe_points, key=lambda k: -k.co[0]):
            if kp.co[0] > after + 1e-6:
                kp.co[0] += by
                kp.handle_left[0] += by
                kp.handle_right[0] += by
        fc.update()


def hold_weapon(arm, m, start, frames, victim, bone, hand="hand_R", pull=6, sink=0.16,
                lean=14.0, reach=0.97):
    """The weapon in `hand` sticks in victim's `bone` (a role or bone name) from `start`
    for `frames` frames, then is pulled out over `pull` frames as the clip resumes.
    The attacker's keys after `start` move later by `frames`. Returns info."""
    sc = bpy.context.scene
    W, Wv = arm.matrix_world, victim.matrix_world
    vb = victim.pose.bones[bone]          # a bone name of the victim's rig
    side = hand[-1]
    up, lo, en = (arm.pose.bones[m[r]] for r in ("upper_arm_" + side, "forearm_" + side, hand))
    hips = arm.pose.bones[m["hips"]]
    sc.frame_set(int(start))
    bpy.context.view_layer.update()
    A = {pb.name: pb.matrix_basis.copy() for pb in arm.pose.bones}
    Hand0 = (W @ en.matrix).copy()
    V0 = (Wv @ vb.matrix).copy()
    rel = V0.inverted() @ Hand0
    H0 = (W @ hips.matrix).copy()
    fwd = _flat(V0.translation - H0.translation)                 # toward the victim
    lat = fwd.cross(Vector((0, 0, 1))).normalized()
    legs = {s_: tuple(arm.pose.bones[m[r + "_" + s_]] for r in ("thigh", "shin", "foot"))
            for s_ in "LR" if all(m.get(r + "_" + s_) in arm.pose.bones for r in ("thigh", "shin", "foot"))}
    an0 = {s_: (W @ legs[s_][2].head).copy() for s_ in legs}
    fr0 = {s_: (W @ legs[s_][2].matrix).to_quaternion() for s_ in legs}
    _shift_keys(arm, int(start), int(frames))
    N = int(frames)
    err = 0.0
    foot_err = 0.0
    track = []
    for i in range(1, N + 1):
        f = int(start) + i
        sc.frame_set(f)
        for pb in arm.pose.bones:
            pb.matrix_basis = A[pb.name]
        bpy.context.view_layer.update()
        Vf = Wv @ vb.matrix
        target = Vf @ rel
        # how far the hand has gone down: the pelvis follows a share of it
        down = max(0.0, Hand0.translation.z - target.translation.z)
        e = min(1.0, down / 0.3)
        Hw = H0.copy()
        Hw.translation = H0.translation - Vector((0, 0, sink * e))
        Rl = Quaternion(lat, math.radians(lean) * e).to_matrix().to_4x4()
        shift = Vector()
        for _ in range(3):
            # the arm alone cannot reach a victim who sinks: the pelvis moves after the
            # hand (flat) until the shoulder is back in reach
            t = Hw.translation + shift
            animio._set_world(arm, hips, Matrix.Translation(t) @ Rl @ Matrix.Translation(-Hw.translation) @ Hw)
            bpy.context.view_layer.update()
            gap = target.translation - (W @ up.head)
            over = gap.length - reach * (up.length + lo.length)
            if over <= 0.002:
                break
            g = _flat(gap)
            shift = shift + g * (over / max(g.dot(gap.normalized()), 0.3))
        # the feet stay where they stood (the pelvis went down and after the hand)
        for s_, (lu, ll, lf) in legs.items():
            pole = (W @ ll.head) + fwd * 0.6 + Vector((0, 0, 0.05))
            solver.two_bone_ik(bpy.context, arm, lu, ll, lf, an0[s_], 1.0, pole=pole, soft=True)
            bpy.context.view_layer.update()
            Mf = W @ lf.matrix
            animio._set_world(arm, lf, Matrix.LocRotScale(Mf.translation, fr0[s_], Mf.to_scale()))
            bpy.context.view_layer.update()
            foot_err = max(foot_err, ((W @ lf.head) - an0[s_]).length)
        solver.two_bone_ik(bpy.context, arm, up, lo, en, target.translation, 1.0, soft=True)
        bpy.context.view_layer.update()
        Mw = W @ en.matrix
        animio._set_world(arm, en, Matrix.LocRotScale(Mw.translation, target.to_quaternion(), Mw.to_scale()))
        bpy.context.view_layer.update()
        err = max(err, ((W @ en.matrix).translation - target.translation).length)
        _key_all(arm, f)
        track.append([round(v, 3) for v in (W @ en.head)])
    # the pull: blend the held arm (and pelvis) back onto the resumed clip
    Hb = {pb.name: pb.matrix_basis.copy() for pb in arm.pose.bones}
    for j in range(1, int(pull) + 1):
        f = int(start) + N + j
        sc.frame_set(f)
        bpy.context.view_layer.update()
        w = _smooth(j / float(pull + 1))
        feet = {s_: ((W @ lf.head).copy(), (W @ lf.matrix).to_quaternion()) for s_, (_, _, lf) in legs.items()}
        for pb in arm.pose.bones:
            a, b = Hb[pb.name].decompose(), pb.matrix_basis.decompose()
            pb.matrix_basis = Matrix.LocRotScale(a[0].lerp(b[0], w), a[1].slerp(b[1], w), a[2].lerp(b[2], w))
        bpy.context.view_layer.update()
        for s_, (lu, ll, lf) in legs.items():      # the blend must not slide the feet
            a_ = an0[s_].lerp(feet[s_][0], w)
            q_ = fr0[s_].slerp(feet[s_][1], w)
            # no pole: the knee keeps the blended pose's own bend plane, so it lands on the clip's
            solver.two_bone_ik(bpy.context, arm, lu, ll, lf, a_, 1.0, soft=True)
            bpy.context.view_layer.update()
            Mf = W @ lf.matrix
            animio._set_world(arm, lf, Matrix.LocRotScale(Mf.translation, q_, Mf.to_scale()))
            bpy.context.view_layer.update()
        _key_all(arm, f)
    return {"start": int(start), "held": [int(start) + 1, int(start) + N],
            "pulled": [int(start) + N + 1, int(start) + N + int(pull)], "victim_bone": vb.name,
            "hand_error_m": round(err, 4), "foot_error_m": round(foot_err, 4), "hand_path": track[:: max(1, N // 6)]}
