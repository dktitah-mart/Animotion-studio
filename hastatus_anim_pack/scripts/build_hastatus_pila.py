"""Hastatus pilum set (Cascadeur Lite 0.48).

  pila_ready        from `relaxed_pila` (two pila upright in the right fist) to `pila_aim`: he steps
                    into the guard stance, passes one pilum to the shield fist (event
                    `pilum_to_shield`), carries the other out to his right side and raises it over the
                    shoulder, point forward.
  pila_ready_one    the same with a single pilum: no hand-over.
  pila_throw        from `pila_aim` to `pila_thrown`: wind back (trunk turned right, weight back), the
                    left foot steps forward, the arm drives over the shoulder, release (event
                    `release`), follow-through low across, the left foot steps back to its place.
  pila_take2        from `pila_thrown` to `pila_aim`: the right hand takes the second pilum from the
                    shield fist (event `pilum_from_shield`) and raises it.

So the volley is pila_ready, pila_throw, pila_take2, pila_throw, then draw_sword_post_throw (0.47),
or pila_ready_one, pila_throw, draw_sword_post_throw.

Props: `pilum` (right fist) and `pilum_spare` (the shield fist), both the pack's
props/prop_pilum_heavy.glb by the props.gd rule (gamepack.ITEMS). extras: `events` (frame and
seconds), `props` (which is shown when), and for the throw `release` (fraction), `release_at` (the
grip point at the release frame, body space, metres), `release_dir` (the pilum's axis there, unit)
and `release_speed_mps` (how fast the grip point moves there).

The right arm is keyed by two-bone IK (the pilum's axis fixed, its roll about the axis searched for
the arm's limits and for the turn nearest the key before) and interpolated between keys in joint
space; the trunk turns and leans by a few keyed angles, the feet step by a leg IK.

    python build_hastatus_pila.py [--clips pila_ready,pila_ready_one,pila_throw,pila_take2]
"""
import os
import sys
import json
import math

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_hastatus_relaxed as R  # noqa: E402
import build_hastatus_draw as D  # noqa: E402
from build_hastatus_relaxed import B, G, LIM, X, Y, Z, gp, poses, copy_loc, blend, plant_feet, feet_of, slerp  # noqa: E402

PACK, CLIPS, PREV, FPS = R.PACK, R.CLIPS, R.PREV, R.FPS
BODY_GLB, SCUTUM_GLB = R.BODY_GLB, R.SCUTUM_GLB
PILUM_GLB = os.path.join(PACK, "props", "prop_pilum_heavy.glb")
SIDE_CLEAR = 0.45
FINGERS_R = poses.finger_bones("R")
ARM_KEY_BONES = D.ARM_KEY_BONES
GRIP_AT = np.array(gp.ITEMS["pilum"]["at"], float)        # the grip point in the hand's axes
smooth, step, arm_to, hermite_quats = D.smooth, D.step, D.arm_to, D.hermite_quats


def track(keys, k):
    """Piecewise smooth curve through (frame, value) keys."""
    if k <= keys[0][0]:
        return np.asarray(keys[0][1], float)
    for (k0, v0), (k1, v1) in zip(keys, keys[1:]):
        if k <= k1:
            w = smooth((k - k0) / max(1e-9, k1 - k0))
            return (1 - w) * np.asarray(v0, float) + w * np.asarray(v1, float)
    return np.asarray(keys[-1][1], float)


def hand_frame(d, a_deg):
    """Hand rotation with its X (the pilum's axis) along d, rolled a_deg about it."""
    d = gp._n(d)
    ref = np.array([-1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, -1.0, 0.0])
    yv = gp._n(ref - (ref @ d) * d)
    M = np.column_stack([d, yv, np.cross(d, yv)])
    return gp.quat_mat(gp.q_axis(d, math.radians(a_deg))) @ M


def arm_quats(L):
    return [np.asarray(L[B.names[b]][1], float) for b in ARM_KEY_BONES]


def qdev(qa, qb):
    return sum(math.degrees(2 * math.acos(min(1.0, abs(float(gp._n(a) @ gp._n(b))))))
               ** 2 for a, b in zip(qa, qb))


def shield_in(body, k0, k1, k2, k3, deg=-32.0):
    """For a hand-over the shield arm swings in at the shoulder toward the chest and both shoulders
    come forward (weight up over k0..k1, held, down over k2..k3), so the right fist reaches the
    shield fist without straining."""
    for k, L in enumerate(body):
        w = smooth((k - k0) / float(k1 - k0)) * (1.0 - smooth((k - k2) / float(k3 - k2)))
        if w > 1e-4:
            R.rotw(L, "RightShoulder", Y, w * 16.0)
            R.rotw(L, "LeftShoulder", Y, -w * 10.0)
            R.rotw(L, "LeftArm", Y, w * deg)


_PTS = gp.model_points(PILUM_GLB)
_LO, _HI = _PTS.min(0), _PTS.max(0)
_C = 0.5 * (_LO + _HI)
XF_SPARE = gp.prop_xf("pilum_spare", _LO, _HI)
Y_RGRIP = _LO[1] + (_HI[1] - _LO[1]) * gp.ITEMS["pilum"]["grip"]


def spare_line(g):
    """World point of the spare where the right fist's grip falls on the shaft (the right pilum's own
    grip height on the model, 12 cm over the shield fist), and the spare's axis (butt to point)."""
    M = g[B.names["LeftHand"]] @ XF_SPARE
    at = lambda y: (M @ np.array([_C[0], y, _C[2], 1.0]))[:3]
    return at(Y_RGRIP), gp._n(at(_HI[1]) - at(_LO[1]))


def on_spare(L, g):
    """Key: the right fist on the spare's shaft just over the shield fist, so the right hand's pilum
    and the spare are the same shaft at the hand-over (no jump when one shows and the other hides)."""
    p, d = spare_line(g)
    return {"grip": p, "d": d}


def solve_key(L, wrist, d=None, rot=None, prevq=None, elbow=None, prev=None, grip=None):
    """IK of the right arm to `wrist` (world) with the hand's X along d (roll searched) or the whole
    hand rotation `rot`. The roll that keeps the arm in its limits and nearest prevq wins."""
    pole = elbow if elbow is not None else G(L)[B.names["RightForeArm"]][:3, 3]
    if rot is not None:
        return arm_to(L, "R", wrist, rot, pole, prev=prev)
    best = None
    for a in range(-180, 180, 15):
        Rh = hand_frame(d, a)
        w = wrist if grip is None else np.asarray(grip, float) - Rh @ np.asarray(GRIP_AT, float)
        # with a twist/roll window from the key before (a path) and without it: the window keeps the
        # forearm from flipping, the open search keeps the arm from drifting off into its limits
        for pv in ((prev, None) if prev is not None else (None,)):
            L_, rep = arm_to(L, "R", w, Rh, pole, prev=pv)
            c = sum(v * v for v in rep["over_deg"].values()) + 4.0 * rep["wrist_error_mm"] \
                + (0.5 * qdev(arm_quats(L_), prevq) if prevq is not None else 0.0)
            if best is None or c < best[0]:
                best = (c, L_, rep)
    return best[1], best[2]


def key_arm(body, keys, start, end, t_end, back_from=None, fixed=None, back_q=None):
    """body: per-frame locals (the arm still as in the body); keys: [(k, fn(L, g) -> dict(wrist, d|rot))].
    The arm goes from start's at 0 through the keys to end's at t_end, Hermite in joint space.
    back_from: keys at or after this frame are solved from the end pose backwards, so a path that
    ends in a fixed pose (the aim) stays on that pose's own twist and roll all the way.
    fixed: {k: arm quats} keys taken as they are (a path already made); back_q: solve every key
    backwards from these quats (the first fixed key), so the keys run into the fixed path smoothly."""
    worst = 0.0
    solved = dict(fixed or {})

    def run(seq, q0):
        nonlocal worst
        prevq, prev_k, prev_tr = q0, None, None
        for k, fn in seq:
            L = body[k]
            spec = fn(L, G(L))
            near = prev_k is not None and abs(k - prev_k) <= 3
            Lk, rep = solve_key(L, spec.get("wrist"), spec.get("d"), spec.get("rot"), prevq,
                                prev=prev_tr if near else None, grip=spec.get("grip"))
            prev_k, prev_tr = k, (rep["forearm_twist_deg"], rep["upper_arm_roll_deg"])
            worst = max(worst, rep["wrist_error_mm"])
            if os.environ.get("PILA_DEBUG"):
                print("key", k, rep["forearm_twist_deg"], rep["upper_arm_roll_deg"], rep["wrist_error_mm"], rep["over_deg"])
            prevq = arm_quats(Lk)
            solved[k] = prevq
    if back_q is not None:
        run(list(reversed(keys)), back_q)
    else:
        fwd = [kf for kf in keys if back_from is None or kf[0] < back_from]
        bwd = [kf for kf in keys if back_from is not None and kf[0] >= back_from]
        run(fwd, arm_quats(start))
        run(list(reversed(bwd)), arm_quats(end))
    ks_all = sorted(solved)
    times = [0] + ks_all + [t_end]
    kq = [arm_quats(start)] + [solved[k] for k in ks_all] + [arm_quats(end)]
    out = []
    for k, L0 in enumerate(body):
        L = copy_loc(L0)
        for j, bn in enumerate(ARM_KEY_BONES):
            ks = [q[j] for q in kq]
            for i in range(1, len(ks)):
                if float(ks[i] @ ks[i - 1]) < 0:
                    ks[i] = -ks[i]
            L[B.names[bn]][1] = list(hermite_quats(times, ks, float(k)))
        out.append(L)
    return out, worst


def turn_trunk(L, yaw, pitch):
    """Trunk turn about the world up (yaw, + = to his left) and lean (pitch, + = forward), spread
    over the three spine bones."""
    for bn, w in (("Spine", 0.3), ("Spine1", 0.35), ("Spine2", 0.35)):
        if abs(yaw) > 1e-6:
            R.rotw(L, bn, Y, w * yaw)
        if abs(pitch) > 1e-6:
            R.rotw(L, bn, X, w * pitch)


# --------------------------------------------------------------------------- poses
RELAXED_PILA = R.BASES["relaxed_pila"]
GUARD = D.GUARD
THROWN = D.THROWN
AIM_D = gp._n(np.array([0.02, 0.2, 1.0]))      # the pilum's axis at the aim: forward, 11 deg up


def make_pila_aim(save=False):
    """`pila_aim`: guard legs, trunk and scutum of reen_guard_k, the pilum raised over the right
    shoulder, point forward and a little up, the fist by the ear (the cocked javelin)."""
    P = poses.load("roman", "reen_guard_k")
    P = poses.copy_bones(P, poses.load("roman", "relaxed_pila"), FINGERS_R)
    L = poses.locals_of(B, P)
    g = G(L)
    sh = g[B.names["RightArm"]][:3, 3]
    wrist = sh + np.array([-0.06, 0.19, -0.12])
    best = None
    for a in range(-180, 180, 10):
        P2, rep = poses.reach(B, P, "R", wrist, hand_frame(AIM_D, a), limits=LIM)
        c = sum(v * v for v in rep["over_deg"].values()) + 4.0 * rep["wrist_error_mm"]
        if best is None or c < best[0]:
            best = (c, P2, rep, a)
    _, P2, rep, a = best
    P2 = dict(P2)
    P2.update({"name": "pila_aim", "role": "pila_ready_end", "state": "combat (2), pilum raised",
               "source": {"from": "reen_guard_k", "right_arm": "two-bone IK, wrist 6 cm out, 19 cm up and 12 cm back of "
                                                               "the shoulder joint, pilum axis forward 11 deg up, roll "
                                                               f"{a} deg (searched for the arm's limits)", "ik": rep},
               "props": {"gladius": "sheathed", "scutum": "LeftHand", "pilum": "RightHand",
                         "pilum_spare": "LeftHand (after pila_ready, before pila_take2)"},
               "notes": ["The cocked pilum: start of pila_throw, end of pila_ready and pila_take2 (0.48).",
                         "Feet and scutum as reen_guard_k, so the throw's step returns to the guard's place."]})
    if save:                     # S1 (0.59): written only when asked (--make-aim), never on import
        poses.save(P2, "roman")
    return poses.locals_of(B, P2)


# S1 (0.59): read from the pose library (it also carries the 0.55 head pass); solved (not saved) only if
# the file is missing. The search above took 40 s on every import.
AIM = poses.locals_of(B, poses.load("roman", "pila_aim")) if os.path.exists(poses.path("roman", "pila_aim")) \
    else make_pila_aim()


def hips_of(g):
    return g[B.names["Hips"]][:3, 3]


def at_left_fist(dx=-0.09, dy=0.0, dz=-0.05):
    """Key: the right fist beside the shield fist, a pilum upright (a little forward)."""
    def fn(L, g):
        return {"wrist": g[B.names["LeftHand"]][:3, 3] + np.array([dx, dy, dz]), "d": np.array([0.04, 1.0, 0.1])}
    return fn


def at_side(up, d):
    """Key: the fist out by the right side, `up` m over the hips, pilum along d."""
    def fn(L, g):
        return {"wrist": hips_of(g) + np.array([-0.25, up, 0.10 - 0.12 * (up - 0.3)]), "d": np.asarray(d, float)}
    return fn


def pose_target(P, d):
    """Key: the fist where pose P has it relative to the hips, pilum along d (the end pose)."""
    gP = G(P)
    off = gP[B.names["RightHand_d"]][:3, 3] - hips_of(gP)

    def fn(L, g):
        return {"wrist": hips_of(g) + off, "d": np.asarray(d, float)}
    return fn


def dense(anchors, every=2):
    """Keys every `every` frames along a straight path (wrist lerp, axis nlerp) between the anchors,
    each anchor evaluated on the frame's own body, so the pilum follows the path and does not swing
    the way a joint-space blend between far-apart keys does."""
    out = []
    for (ka, fa), (kb, fb) in zip(anchors, anchors[1:]):
        for k in range(ka, kb, every):
            u = smooth((k - ka) / float(kb - ka))

            def fn(L, g, fa=fa, fb=fb, u=u):
                a, b = fa(L, g), fb(L, g)
                return {"wrist": (1 - u) * a["wrist"] + u * b["wrist"], "d": gp._n((1 - u) * gp._n(a["d"]) + u * gp._n(b["d"]))}
            out.append((k, fn))
    out.append(anchors[-1])
    return out


def carry_low():
    """Key: the carry fist by the right hip, a little forward, pilum upright."""
    def fn(L, g):
        return {"wrist": hips_of(g) + np.array([-0.24, 0.08, 0.22]), "d": np.array([0.0, 1.0, 0.1])}
    return fn


def lift_front():
    """Key: the fist lifted in front of the right breast, the pilum still upright and a little
    forward, its butt in front of the thigh."""
    def fn(L, g):
        return {"wrist": hips_of(g) + np.array([-0.28, 0.42, 0.30]), "d": np.array([0.08, 1.0, 0.15])}
    return fn


def lift_high():
    """Key: the fist at the ear in front of the shoulder, the point tipping forward, the butt going
    back past the outside of the right hip (not through the thigh)."""
    def fn(L, g):
        return {"wrist": hips_of(g) + np.array([-0.27, 0.62, 0.18]), "d": np.array([0.05, 0.75, 0.65])}
    return fn


def in_front(up):
    """Key: the fist in front of the belly, a little right of centre, pilum upright and forward of
    the face (the way across from the shield fist to the right side)."""
    def fn(L, g):
        return {"wrist": hips_of(g) + np.array([-0.08, up, 0.32]), "d": np.array([0.0, 1.0, 0.18])}
    return fn


LIFT_FROM, LIFT_TO = 10, 30      # the one-pilum ready's lift: carry fist at 10, the aim at 30
_LIFT = None


def lift_quats():
    """The right arm of the one-pilum ready from the carry by the hip up to the aim, frame by frame
    (made once): the two-pilum ready and the second pilum's take end with the very same lift."""
    global _LIFT
    if _LIFT is None:
        fr, _, _ = ready_frames(True)
        _LIFT = [arm_quats(fr[k]) for k in range(LIFT_FROM, LIFT_TO + 1)]
    return _LIFT


def lift_fixed(k0, every=2):
    """The lift as fixed keys starting at frame k0 (carry fist) and ending on the aim."""
    q = lift_quats()
    out = {k0 + i: q[i] for i in range(0, len(q), every)}
    out[k0 + len(q) - 1] = q[-1]
    return out


# --------------------------------------------------------------------------- clips
def ready_frames(one):
    n = 37 if one else 54     # two: hand-over at 24, the lift from 31 to 51
    k_hand = None if one else 24
    steps = [("L", 4, 12), ("R", 12, 21)] if one else [("L", 5, 14), ("R", 15, 25)]
    span = 22.0 if one else 27.0
    T0, T1 = feet_of(RELAXED_PILA), feet_of(AIM)
    body = []
    for k in range(n):
        L = blend(RELAXED_PILA, AIM, smooth((k - 2) / span))
        for bn in FINGERS_R:            # the fist stays closed round the shafts
            L[B.names[bn]] = copy_loc(RELAXED_PILA)[B.names[bn]]
        tg = {}
        for side in ("L", "R"):
            s0, s1 = next(((a, b) for sd, a, b in steps if sd == side))
            tg[side] = step(T0[side], T1[side], (k - s0) / (s1 - s0))
        plant_feet(L, tg)
        body.append(L)
    if not one:
        shield_in(body, 12, 20, k_hand + 3, k_hand + 9)
    if one:
        keys = dense([(10, carry_low()), (17, lift_front()), (23, lift_high()), (28, pose_target(AIM, AIM_D))])
        t_end = 30
    else:
        # the hand-over once the shield is up, then the same lift as with one pilum
        keys = [(k_hand - 4, on_spare), (k_hand + 2, on_spare)]
        fixed = lift_fixed(k_hand + 7)
        t_end = max(fixed) + 1
    if one:
        fr, err = key_arm(body, keys, RELAXED_PILA, AIM, t_end)
    else:
        fr, err = key_arm(body, keys, RELAXED_PILA, AIM, t_end, fixed=fixed, back_q=fixed[min(fixed)])
    fr[0], fr[-1] = copy_loc(RELAXED_PILA), copy_loc(AIM)
    return fr, err, k_hand


THROW_N, K_REL = 40, 16


def throw_frames():
    """The pilum keeps pointing at the target while the trunk winds and unwinds (the arm, not the
    point, goes back); the release is over the front of the shoulder with the forearm nearly upright,
    where a fist grip holds the shaft level."""
    n = THROW_N
    yaw = [(0, 0.0), (11, -12.0), (K_REL, 10.0), (23, 14.0), (33, 3.0), (39, 0.0)]
    pitch = [(0, 0.0), (11, -5.0), (K_REL, 8.0), (23, 14.0), (33, 3.0), (39, 0.0)]
    hip = [(0, (0, 0, 0)), (11, (0.0, 0.0, -0.04)), (K_REL, (0.0, -0.03, 0.11)), (25, (0.0, -0.035, 0.14)),
           (36, (0.0, 0.0, 0.0)), (39, (0, 0, 0))]
    F = feet_of(AIM)
    fwd = F["L"].copy()
    fwd[:3, 3] += np.array([0.0, 0.0, 0.30])
    body = []
    for k in range(n):
        L = copy_loc(AIM)
        if k > K_REL:                   # the hand opens after the release
            w = smooth((k - K_REL) / 6.0)
            for bn in FINGERS_R:
                i = B.names[bn]
                L[i][1] = slerp(AIM[i][1], THROWN[i][1], w)
        L[B.names["Hips"]][0] = list(np.asarray(L[B.names["Hips"]][0], float) + track(hip, k))
        turn_trunk(L, float(track(yaw, k)), float(track(pitch, k)))
        # 0.53: with the trunk pitched over the stepping left leg the board's lower rim went into the
        # shin (f19-26); the shield arm comes up and out a little through the follow-through
        wb = smooth((k - 13) / 6.0) * (1.0 - smooth((k - 30) / 7.0))
        if wb > 1e-4:
            R.rotw(L, "LeftArm", X, -12.0 * wb)
            R.rotw(L, "LeftArm", Z, 5.0 * wb)
        if k <= 14:
            tl = step(F["L"], fwd, (k - 5) / 8.0, lift=0.06)
        else:
            tl = step(fwd, F["L"], (k - 25) / 9.0, lift=0.05)
        plant_feet(L, {"L": tl, "R": F["R"]})
        body.append(L)
    gT = G(THROWN)
    w_thr = gT[B.names["RightHand_d"]][:3, 3]
    r_thr = gp._ortho(gT[B.names["RightHand"]][:3, :3])

    def by_shoulder(off, up_deg):
        def fn(L, g):
            sh = g[B.names["RightArm"]][:3, 3]
            side = gp._n(np.cross(AIM_D, Y))
            return {"wrist": sh + np.asarray(off, float), "d": gp.quat_mat(gp.q_axis(side, math.radians(up_deg))) @ AIM_D}
        return fn

    def follow(k):
        def fn(L, g):
            Ry = gp.quat_mat(gp.q_axis(Y, math.radians(float(track(yaw, k)))))
            return {"wrist": w_thr + track(hip, k) + np.array([0.06, 0.0, 0.08]), "rot": Ry @ r_thr}
        return fn
    keys = [(11, by_shoulder([-0.08, 0.17, -0.28], 8.0)), (14, by_shoulder([-0.06, 0.30, -0.06], 5.0)),
            (K_REL, by_shoulder([-0.02, 0.40, 0.16], 0.0))]
    fr, err = key_arm(body, keys, AIM, THROWN, 31)
    fr[0], fr[-1] = copy_loc(AIM), copy_loc(THROWN)
    return fr, err


def take2_frames():
    n, k_take = 40, 12        # the lift (20 frames) from 16 to 36, the aim held to 39
    body = []
    yaw = [(0, 0.0), (10, 9.0), (k_take + 2, 8.0), (22, 0.0)]
    for k in range(n):
        L = copy_loc(THROWN)
        w = smooth((k - 6) / 6.0)       # the open hand closes round the shaft
        for bn in FINGERS_R:
            i = B.names[bn]
            L[i][1] = slerp(THROWN[i][1], AIM[i][1], w)
        turn_trunk(L, float(track(yaw, k)), 0.0)
        plant_feet(L, feet_of(THROWN))
        body.append(L)
    shield_in(body, 3, 9, k_take + 2, k_take + 8)
    keys = [(9, on_spare), (k_take + 1, on_spare)]
    fixed = lift_fixed(k_take + 4)
    fr, err = key_arm(body, keys, THROWN, AIM, max(fixed) + 1, fixed=fixed, back_q=fixed[min(fixed)])
    fr[0], fr[-1] = copy_loc(THROWN), copy_loc(AIM)
    return fr, err, k_take


# --------------------------------------------------------------------------- write and check
def grip_point(g):
    H = g[B.names["RightHand"]]
    return (H @ np.append(GRIP_AT, 1.0))[:3], gp._n(gp._ortho(H[:3, :3]) @ X)


def finish(name, frames, base_pose, label, events, shown, extra=None, share=None):
    out = os.path.join(CLIPS, f"{name}.glb")
    failed = out[:-4] + ".FAILED.glb"
    for p in (out, failed):
        if os.path.exists(p):
            os.remove(p)
    n = len(frames)
    seconds = (n - 1) / FPS
    gp.write_clip(R.TEMPLATE, out, frames, B, name=name)
    ev = {k: {"frame": int(v), "time_s": round(v / FPS, 4)} for k, v in events.items()}
    props = {"gladius": "sheathed", "scutum": "LeftHand"}
    props.update({it: f"{gp.ITEMS[it]['socket']}, frames {a}-{b}" for it, (a, b) in shown.items()})
    ex = {"base_pose": base_pose, "events": ev, "props": props, "side_clear_m": SIDE_CLEAR}
    ex.update(extra or {})
    rel = ex.pop("release_frac", None)
    gp.set_meta(out, out, name, seconds, True, move=0.0, release=rel, label=label, extra=ex)
    props = {it: PILUM_GLB for it in ("pilum", "pilum_spare") if it in shown}
    props["scutum"] = SCUTUM_GLB
    acc = gp.check_clip(out, BODY_GLB, "once", props=props,
                        step=1, prop_frames={it: (a / FPS, b / FPS) for it, (a, b) in shown.items()},
                        accept={"side_clear": SIDE_CLEAR, "side_items": ("pilum",),
                                "side_within": {"pilum_spare": "scutum"},
                                "share_grip": {it: (sock, a / FPS, b / FPS) for it, (sock, a, b) in (share or {}).items()}})
    print("ACCEPT:", name, "OK" if acc["ok"] else "FAIL", acc["fails"], flush=True)
    if not acc["ok"]:
        os.replace(out, failed)
    with open(os.path.join(PREV, f"{name}_check.json"), "w", encoding="utf-8") as fh:
        json.dump({"summary": {"clip": os.path.basename(out if acc["ok"] else failed), "seconds": seconds,
                               "events": ev, "extras": ex, "accept": acc}}, fh, indent=1, default=str)
    return acc


def build(name):
    if name in ("pila_ready", "pila_ready_one"):
        one = name.endswith("_one")
        fr, err, k_hand = ready_frames(one)
        n = len(fr)
        shown = {"pilum": (0, n - 1)}
        events = {}
        if not one:
            shown["pilum_spare"] = (k_hand, n - 1)
            events["pilum_to_shield"] = k_hand
        return finish(name, fr, {"start": "relaxed_pila", "end": "pila_aim"},
                      "Ready the pilum" + (" (one)" if one else ", one to the shield hand"), events, shown,
                      {"ik_wrist_error_mm": err, "carry": "pila" if not one else "pilum"},
                      share=None if one else {"pilum": ("LeftHand", k_hand - 6, k_hand + 3)})
    if name == "pila_throw":
        fr, err = throw_frames()
        g1, g0 = G(fr[K_REL]), G(fr[K_REL - 1])
        p1, d1 = grip_point(g1)
        p0, _ = grip_point(g0)
        extra = {"release_frac": round(K_REL / (len(fr) - 1), 4),
                 "release_at": [round(float(v), 4) for v in p1], "release_dir": [round(float(v), 4) for v in d1],
                 "release_speed_mps": round(float(np.linalg.norm(p1 - p0) * FPS), 2),
                 "spare": "pilum_spare stays in the shield fist on the first of two throws",
                 "ik_wrist_error_mm": err}
        return finish(name, fr, {"start": "pila_aim", "end": "pila_thrown"}, "Throw the pilum",
                      {"release": K_REL}, {"pilum": (0, K_REL), "pilum_spare": (0, len(fr) - 1)}, extra)
    if name == "pila_take2":
        fr, err, k_take = take2_frames()
        return finish(name, fr, {"start": "pila_thrown", "end": "pila_aim"}, "Take the second pilum",
                      {"pilum_from_shield": k_take}, {"pilum_spare": (0, k_take), "pilum": (k_take, len(fr) - 1)},
                      {"ik_wrist_error_mm": err}, share={"pilum": ("LeftHand", k_take - 1, k_take + 4),
                                                         "pilum_spare": ("RightHand", k_take - 3, k_take)})
    raise SystemExit(f"unknown clip {name}")


ALL = ["pila_ready", "pila_ready_one", "pila_throw", "pila_take2"]

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--make-aim" in argv:     # re-solve pila_aim and save it (run head_forward.py after: it adds the 0.55 head pass)
        make_pila_aim(save=True)
        if "--clips" not in argv:
            raise SystemExit(0)
    want = argv[argv.index("--clips") + 1].split(",") if "--clips" in argv else ALL
    res = {nm: build(nm) for nm in want}
    print("SUMMARY:", json.dumps({k: {"ok": v["ok"], "lint": v["lint_proxy"]["warnings"], "fails": v["fails"]}
                                  for k, v in res.items()}))
