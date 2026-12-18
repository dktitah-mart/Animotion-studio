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


# ---------------------------------------------------------------------------------------------
# 0.41: paired finishers in one call (api.paired_finisher)
#
# The attacker's clip comes from phases (api.compose_clip), the victim lives in a combat idle
# and takes the blows (api.hit_preset "add"), fit_pair stands him where the thrust lands, the
# hand is led the last centimetres (arm IK) so the point goes into the target at the asked
# depth, both freeze on the hit-stop, the victim kneels while the weapon stays in the wound
# (hold_weapon), the blade comes out straight back along its own axis (grip.slide on a rail
# that rides the victim's bone), the victim goes to the ragdoll and the attacker ends in his
# guard. attacker.glb, victim.glb and sync_meta.json go to export_dir.

# frames at 30 fps; hand points in the attacker's space (he stands at the origin facing -Y)
TEMPLATES = {
    "chest_impale_kickoff": {
        "target": "chest", "penetration_m": 0.20,
        "phases": [
            {"frame": 1, "pose": "guard"},
            {"frame": 10, "hand_R": {"at": [-0.15, 0.20, 1.10]}, "chest_turn_deg": 14,
             "orient": {"hand_R": {"ref": "blade", "dir": [0.05, -1.0, 0.08]}}},
            {"frame": 18, "hand_R": {"at": [-0.05, -0.40, 1.16]}, "snap": 1.6, "chest_turn_deg": -10,
             "step": {"foot": "L", "fwd": 0.18},
             "orient": {"hand_R": {"ref": "blade", "dir": [0.03, -1.0, 0.02]}}},
            {"frame": 26, "hand_R": {"at": [-0.13, 0.02, 1.10]}, "hand_L": {"at": [0.06, -0.42, 1.12]},
             "snap": 1.4},
            {"frame": 42, "pose": "guard"},
        ],
        "entry": 18, "events": {"kick_off": 26},
    },
    "shield_bash_throat_thrust": {
        "target": "neck", "penetration_m": 0.14,
        "phases": [
            {"frame": 1, "pose": "guard"},
            {"frame": 8, "hand_L": {"at": [0.06, -0.48, 1.18]}, "snap": 1.6, "chest_turn_deg": 12,
             "step": {"foot": "L", "fwd": 0.15}},
            {"frame": 14, "hand_L": {"at": [0.04, -0.30, 1.10]}, "hand_R": {"at": [-0.15, 0.16, 1.24]},
             "orient": {"hand_R": {"ref": "blade", "dir": [0.05, -1.0, 0.15]}}},
            {"frame": 20, "hand_R": {"at": [-0.03, -0.42, 1.34]}, "snap": 1.6, "chest_turn_deg": -12,
             "orient": {"hand_R": {"ref": "blade", "dir": [0.0, -1.0, 0.12]}}},
            {"frame": 28, "hand_R": {"at": [-0.14, 0.02, 1.12]}},
            {"frame": 42, "pose": "guard"},
        ],
        "entry": 20, "bash": 8,
    },
    "hamstring_slash_back_thrust": {
        "target": "chest", "penetration_m": 0.18,
        "phases": [
            {"frame": 1, "pose": "guard"},
            {"frame": 8, "hand_R": {"at": [-0.24, 0.04, 1.24]},
             "orient": {"hand_R": {"ref": "blade", "dir": [-0.3, -0.6, 0.7]}}},
            {"frame": 14, "hand_R": {"at": [0.06, -0.42, 0.66]}, "snap": 1.6,
             "step": {"foot": "L", "fwd": 0.20},
             "orient": {"hand_R": {"ref": "blade", "dir": [0.6, -0.6, -0.4]}}},
            {"frame": 24, "hand_R": {"at": [-0.10, -0.12, 1.32]},
             "orient": {"hand_R": {"ref": "blade", "dir": [0.0, -0.5, -0.86]}}},
            {"frame": 32, "hand_R": {"at": [-0.04, -0.42, 0.92]}, "snap": 1.5,
             "orient": {"hand_R": {"ref": "blade", "dir": [0.0, -0.45, -0.89]}}},
            {"frame": 40, "hand_R": {"at": [-0.13, 0.0, 1.10]}},
            {"frame": 54, "pose": "guard"},
        ],
        "entry": 32, "slash": 14, "kneel_at": 15,
    },
}

# the target's aim point: a bone role and how far along it (0 head .. 1 tail), or a blend
TARGETS = {
    "chest": ("chest", 0.5), "neck": ("neck", 0.5), "stomach": ("hips", "chest", 0.55),
    "shoulder_L": ("upper_arm_L", 0.1), "shoulder_R": ("upper_arm_R", 0.1), "head": ("head", 0.3),
}


def _aim(V, mV, target):
    """(world aim point, the bone that carries it) of a target on the victim, current frame."""
    W = V.matrix_world
    spec = TARGETS.get(target, (target, 0.5))
    if len(spec) == 3:
        a, b, t = (V.pose.bones[mV.get(spec[0], spec[0])], V.pose.bones[mV.get(spec[1], spec[1])], spec[2])
        return (W @ a.head).lerp(W @ b.head, t), b
    pb = V.pose.bones[mV.get(spec[0], spec[0])]
    return (W @ pb.head).lerp(W @ pb.tail, spec[1]), pb


def _tip_local(weapon, grip_world):
    """The weapon's point in its own axes: the vertex farthest from the grip along its long axis."""
    import numpy as np
    co = np.empty(len(weapon.data.vertices) * 3)
    weapon.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    size = co.max(0) - co.min(0)
    ax = int(np.argmax(size))
    g = np.array(weapon.matrix_world.inverted() @ grip_world)
    far = co[np.argmax(np.abs(co[:, ax] - g[ax]))]
    side = 1.0 if far[ax] > g[ax] else -1.0
    sel = co[(co[:, ax] - g[ax]) * side >= (np.abs(co[:, ax] - g[ax]).max() - 1e-4)]
    tip = sel.mean(0)
    return Vector(tip)


def _body_mesh(arm):
    ms = [o for o in bpy.data.objects if o.type == "MESH" and (o.parent == arm or any(
        md.type == "ARMATURE" and md.object == arm for md in o.modifiers))]
    return max(ms, key=lambda o: len(o.data.vertices)) if ms else None


def _skin_entry(body, origin, d, length=1.2):
    """First hit of the ray origin -> origin + d*length on the deformed body (world), or None."""
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get()
    ev = body.evaluated_get(dg)
    tree = BVHTree.FromObject(ev, dg)
    Mi = body.matrix_world.inverted()
    o_l = Mi @ origin
    d_l = (Mi.to_3x3() @ d).normalized()
    hit = tree.ray_cast(o_l, d_l, length / max(body.matrix_world.to_scale()))
    if hit[0] is None:
        return None
    return body.matrix_world @ hit[0]


def _freeze(arm, f0, f1):
    """Key the pose of f0 on f0+1..f1 (the hit-stop)."""
    sc = bpy.context.scene
    sc.frame_set(f0)
    A = {pb.name: pb.matrix_basis.copy() for pb in arm.pose.bones}
    for f in range(f0 + 1, f1 + 1):
        sc.frame_set(f)
        for pb in arm.pose.bones:
            pb.matrix_basis = A[pb.name]
        bpy.context.view_layer.update()
        _key_all(arm, f)


def _export(objs, path):
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.export_scene.gltf(filepath=path, use_selection=True, export_format="GLB",
                              export_animations=True, export_force_sampling=True)


def paired(attacker, victim, weapon, shield=None, template="shield_bash_throat_thrust",
           target_bone=None, penetration_m=None, hold_frames=16, victim_end="kneel_then_ragdoll",
           export_dir=None, hitstop=3, pull_margin=0.03, lead_frames=6, settle_s=1.6,
           name=None):
    from . import api, grip
    sc = bpy.context.scene
    A, V = api._armature(attacker), api._armature(victim)
    mA, mV = api._map(A), api._map(V)
    wp = bpy.data.objects[weapon] if isinstance(weapon, str) else weapon
    sh = (bpy.data.objects[shield] if isinstance(shield, str) else shield) if shield else None
    tpl = TEMPLATES[template] if isinstance(template, str) else dict(template)
    tname = template if isinstance(template, str) else tpl.get("name", "custom")
    target = target_bone or tpl.get("target", "chest")
    pen = float(penetration_m if penetration_m is not None else tpl.get("penetration_m", 0.15))
    fps = sc.render.fps / sc.render.fps_base
    phases = tpl["phases"]
    f_entry = int(tpl["entry"])
    f_last = int(phases[-1]["frame"])
    hold = int(hold_frames)
    hs = int(hitstop)
    end_a = f_last + hold
    settle = int(round(settle_s * fps))
    ragdoll = victim_end in ("ragdoll", "kneel_then_ragdoll")
    end_v = max(end_a + 12, f_entry + hold + 12 + (2 * settle if ragdoll else 0))
    info = {"template": tname, "target": target, "penetration_m": pen}

    # 1) the attacker's clip from phases, weapon and shield in the fists for all of it
    grips = [{"object": wp.name, "hand": "R", "from": 1, "to": f_last}]
    if sh is not None:
        grips.append({"object": sh.name, "hand": "L", "from": 1, "to": f_last})
    r = api.compose_clip(phases, armature=A.name, in_place=False, grips=grips,
                         name=name or f"{tname}_attacker")
    info["compose"] = {"settled_mm": r.get("settled_mm"), "anchor_shift": r.get("anchor_shift")}

    # 2) the victim: a living guard, the blows before the thrust
    api.combat_idle(V.name, frames=(1, end_v), pose="guard")
    sc.frame_end = max(sc.frame_end, end_v)
    sc.frame_set(1)
    push = V.matrix_world.translation - A.matrix_world.translation
    push.z = 0.0
    push = push.normalized() if push.length > 1e-6 else Vector((0, -1, 0))
    events = [{"name": "start", "frame": 1}]
    for ev in ("bash", "slash"):
        if tpl.get(ev):
            api.hit_preset("shield_push_back", armature=V.name, frame=int(tpl[ev]), direction=[float(x) for x in push],
                           strength=1.0 if ev == "bash" else 0.5, step="preset" if ev == "bash" else None)
            events.append({"name": "shield_bash" if ev == "bash" else "hamstring_slash",
                           "frame": int(tpl[ev])})
    knelt_early = tpl.get("kneel_at") is not None and int(tpl["kneel_at"]) < f_entry
    if knelt_early:
        k0 = int(tpl["kneel_at"])
        kneel(V, mV, k0, frames=14, end_hold=max(0, end_v - k0 - 14))

    # 3) the tip of the weapon, and the victim stood where the thrust lands
    sc.frame_set(f_entry)
    hb = grip.hand_bone(A, "R")
    P, _ = grip.fist(A, hb, "R")
    tip_l = _tip_local(wp, P)
    hits = [{"frame": f_entry, "point": {"object": wp.name, "local": list(tip_l)},
             "target": {"bone": mV.get(TARGETS.get(target, (target,))[0], target)}, "weight": 3.0}]
    if tpl.get("bash") and sh is not None:
        hits.append({"frame": int(tpl["bash"]), "point": {"object": sh.name},
                     "target": {"bone": "chest", "radius": 0.16}, "weight": 1.0})
    fit = api.fit_pair(A.name, V.name, hits, move="victim", turn=20.0, keep_floor=True)
    info["fit"] = fit

    # 4) the last centimetres with the arm: the point enters through the aim point to `pen`
    sc.frame_set(f_entry)
    aim, vb = _aim(V, mV, target)
    Mw = wp.matrix_world
    tip = Mw @ tip_l
    P, _ = grip.fist(A, hb, "R")
    d = (tip - P).normalized()
    body = _body_mesh(V)
    E = _skin_entry(body, aim - d * 0.6, d) if body is not None else None
    if E is None or (E - aim).dot(d) > 0.0:
        E = aim - d * min(pen, 0.08)
    # the point goes at least past the aim point (a hand or an arm in the way: a longer path)
    pen_eff = max(pen, (aim - E).dot(d) + 0.015)
    info["penetration_used_m"] = round(pen_eff, 4)
    T = E + d * pen_eff
    delta = T - tip
    info["lead_m"] = round(delta.length, 4)
    k = max(1, int(lead_frames))
    for f in range(f_entry - k + 1, f_entry + 1):
        sc.frame_set(f)
        w = _smooth((f - (f_entry - k)) / float(k))
        Hw = grip._norm(grip._hand_world(A, hb))
        grip.place_hand(A, "R", Matrix.Translation(delta * w) @ Hw, f)
    sc.frame_set(f_entry)
    tip = wp.matrix_world @ tip_l
    d = (tip - grip.fist(A, hb, "R")[0]).normalized()
    E2 = _skin_entry(body, tip - d * 0.6, d) if body is not None else E
    E2 = E2 if E2 is not None else E
    seg = tip - E2
    tt = max(0.0, min(1.0, (aim - E2).dot(seg) / max(seg.length_squared, 1e-12)))
    miss = (aim - (E2 + seg * tt)).length
    info["entry"] = {"frame": f_entry, "miss_mm": round(miss * 1000, 2),
                     "depth_m": round(seg.dot(d), 4), "tip_to_aim_mm": round((tip - aim).length * 1000, 1)}
    events.append({"name": "thrust_entry", "frame": f_entry})
    Vb0 = (V.matrix_world @ vb.matrix).copy()
    tip_in_bone = Vb0.inverted() @ tip

    # 5) hit-stop, the victim sinks, the weapon stays in the wound
    _freeze(V, f_entry, f_entry + hs)
    if not knelt_early and victim_end in ("kneel", "kneel_then_ragdoll"):
        kneel(V, mV, f_entry + hs, frames=20, end_hold=max(0, end_v - f_entry - hs - 20))
    elif not knelt_early:
        _freeze(V, f_entry + hs, f_entry + hold)
    events.append({"name": "hitstop", "frame": f_entry, "frames": hs})
    hw = hold_weapon(A, mA, f_entry, hold, V, vb.name, hand="hand_R", pull=6)
    drift = 0.0
    for f in range(f_entry, f_entry + hold + 1):
        sc.frame_set(f)
        Vb = V.matrix_world @ vb.matrix
        drift = max(drift, ((wp.matrix_world @ tip_l) - Vb @ tip_in_bone).length)
    info["hold"] = {"frames": [f_entry, f_entry + hold], "drift_mm": round(drift * 1000, 2),
                    "hand_error_mm": round(hw["hand_error_m"] * 1000, 2)}
    events.append({"name": "hold", "frame": f_entry, "frames": hold})

    # 6) the pull: the wound is a rail in the victim's bone (it sinks and turns with him), the
    # blade goes out only along it, the fist follows the blade with the arm (grip.slide)
    f_pull = f_entry + hold
    sc.frame_set(f_entry)
    wound = bpy.data.objects.new(f"CL_wound_{tname}", None)
    sc.collection.objects.link(wound)
    zq = (-d).to_track_quat("Z", "Y")
    wound.parent = V
    wound.parent_type = "BONE"
    wound.parent_bone = vb.name
    bpy.context.view_layer.update()
    Wm = Matrix.Translation(E2) @ zq.to_matrix().to_4x4()
    wound.matrix_world = Wm
    bpy.context.view_layer.update()
    grip.release(wp, keep="motion", frames=(1, end_a))
    sl = grip.slide(wp, wound, armature=A.name, side="R", frames=(f_pull, end_a),
                    clear_margin=float(pull_margin), on_hand=True)
    f_out = int(sl.get("exit_frame") or f_pull)
    info["pull"] = {k_: sl.get(k_) for k_ in ("frames", "exit_frame", "travel_m", "lateral_mm_max", "fist_err_mm")}
    info["wound_rail"] = wound.name
    events.append({"name": "pull", "frame": f_pull})
    events.append({"name": "blade_out", "frame": f_out})
    if ragdoll:
        # limp once the blade is out
        rg = api.ragdoll_fall(V.name, start=f_out, end=f_out + settle, blend=6, pin=4)
        info["ragdoll"] = {k_: rg.get(k_) for k_ in ("start", "end", "rest_frame", "max_jump_deg")}
        events.append({"name": "ragdoll", "frame": f_out})
    for nm, fr in (tpl.get("events") or {}).items():
        events.append({"name": nm, "frame": int(fr) + (hold if int(fr) > f_entry else 0)})
    events.append({"name": "guard", "frame": end_a})
    # the props get keys of their own (the export has no sockets)
    for ob_ in (wp, sh):
        if ob_ is not None and ob_.get(grip.TAG):
            grip.release(ob_, keep="motion", frames=(1, end_a))

    # 7) for Godot
    sc.frame_set(1)
    Ha = A.matrix_world @ A.pose.bones[mA["hips"]].head
    Hv = V.matrix_world @ V.pose.bones[mV["hips"]].head
    yaw_a = A.matrix_world.to_euler().z
    yaw_v = V.matrix_world.to_euler().z
    rel = A.matrix_world.inverted() @ V.matrix_world.translation
    events.sort(key=lambda e: e["frame"])
    for e in events:
        e["time_s"] = round((e["frame"] - 1) / fps, 4)
    meta = {"template": tname, "fps": fps, "frames": [1, max(end_a, end_v)],
            "sync_distance_m": round(Vector((Hv.x - Ha.x, Hv.y - Ha.y)).length, 4),
            "victim_offset_m": [round(rel.x, 4), round(rel.y, 4)],
            "victim_yaw_deg": round(math.degrees(yaw_v - yaw_a), 3),
            "target": target, "penetration_m": round(info["entry"]["depth_m"], 4),
            "events": events, "hitstop_frames": hs,
            "duration_s": round((max(end_a, end_v) - 1) / fps, 4),
            "attacker_end_frame": end_a, "victim_end": victim_end}
    info["sync_meta"] = meta
    if export_dir:
        import json
        import os
        os.makedirs(export_dir, exist_ok=True)
        sc.frame_start, sc.frame_end = 1, max(end_a, end_v)
        a_objs = [A] + [o for o in bpy.data.objects if o.parent == A and o.type == "MESH"] + [wp] + ([sh] if sh else [])
        v_objs = [V] + [o for o in bpy.data.objects if o.parent == V and o.type == "MESH"]
        _export(a_objs, os.path.join(export_dir, "attacker.glb"))
        _export(v_objs, os.path.join(export_dir, "victim.glb"))
        with open(os.path.join(export_dir, "sync_meta.json"), "w") as fh:
            json.dump(meta, fh, indent=1)
        info["files"] = [os.path.join(export_dir, n) for n in ("attacker.glb", "victim.glb", "sync_meta.json")]
    return info
