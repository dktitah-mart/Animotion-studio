"""Hastatus draw and sheathe (Cascadeur Lite 0.47).

  draw_sword              from `relaxed` (empty right hand, sword in the sheath) to `reen_guard_k`
                          in 1.3 s (39 frames): the hand goes to the hilt on the high right hip, the
                          blade comes out along the sheath, its point drops to hang beside the right
                          thigh and turns forward up into the guard, while the feet step out into
                          the guard stance (left forward, right back). Ends exactly on the pose.
  draw_sword_post_throw   the same draw from `pila_thrown` (the stance a pilum throw ends in, 0.48:
                          guard legs and scutum, the throwing arm low in front): no steps, 40 frames.
  sheathe                 back from `reen_guard_k` to `relaxed`, 1.3 s: the draw played backwards,
                          the head down to the sheath while the point finds it.

The grip and the pull follow the hand path of `march_stop_draw` (frames 88-102, relative to the
hips), pulled 9 cm forward and turned 12 deg in so the point stays in the soldier's own space. The
right arm is keyed by two-bone IK (the grip, mid pull, the clear, the point hanging down halfway,
the point forward three quarters of the way) and interpolated between keys in joint space, the
forearm turning over evenly from the grip's twist to the guard's. The source clip's own way into
the guard (the blade swung out past the shoulder) is not used: it reaches 0.64 m to the side. The
rest of the body blends between the two library poses, the feet by stepping (lift, carry, land
flat) and a leg IK.

Events (extras.events, frame 0-based and seconds): draw: `sheathed_hilt_hide` and `gladius_show` on
the grip frame, `guard` on the last frame; sheathe: `gladius_hide` and `sheathed_hilt_show` on the
frame the hilt is back in the sheath. The check counts the gladius only while it is shown, and
refuses a blade more than 0.45 m to the side of the hips (the neighbour's place in the line).

    python build_hastatus_draw.py [--clips draw_sword,draw_sword_post_throw,sheathe]
"""
import os
import sys
import json
import functools
import math

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_hastatus_relaxed as R  # noqa: E402
from build_hastatus_relaxed import B, G, LIM, X, Y, Z, gp, poses, copy_loc, blend, plant_feet, feet_of, slerp  # noqa: E402

PACK, CLIPS, PREV, FPS = R.PACK, R.CLIPS, R.PREV, R.FPS
BODY_GLB, SCUTUM_GLB = R.BODY_GLB, R.SCUTUM_GLB
GLADIUS_GLB = os.path.join(PACK, "props", "prop_01_LOD0.glb")
SRC_GLB = os.path.join(CLIPS, "march_stop_draw.glb")
SIDE_CLEAR = 0.45
RIGHT_ARM = ["RightShoulder", "RightArm", "RightForeArm", "RightHand_d", "RightHand"]
FINGERS_R = poses.finger_bones("R")


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def rel(g, bone):
    return np.linalg.inv(g[B.names["Hips"]]) @ g[B.names[bone]]


# --------------------------------------------------------------------------- poses
def pose_locals(name):
    return poses.locals_of(B, poses.load("roman", name))


def make_pila_thrown(save=False):
    """The stance a pilum throw ends in (0.48 ends there, 0.47 draws from it): guard legs, trunk and
    scutum of reen_guard_k, the throwing arm low in front after the follow-through, hand open."""
    P = poses.load("roman", "reen_guard_k")
    REL = poses.load("roman", "relaxed")
    P = poses.copy_bones(P, REL, FINGERS_R)
    g = G(poses.locals_of(B, P))
    hips = g[B.names["Hips"]][:3, 3]
    wrist = hips + np.array([-0.16, 0.02, 0.34])
    grel = G(poses.locals_of(B, REL))
    hand = gp._ortho(grel[B.names["RightHand"]][:3, :3])
    hand = gp.quat_mat(gp.q_axis(X, math.radians(-55))) @ hand      # palm down, fingers forward
    P2, rep = poses.reach(B, P, "R", wrist, hand, limits=LIM)
    P2 = dict(P2)
    P2.update({"name": "pila_thrown", "role": "after_throw", "state": "combat (2), empty right hand",
               "source": {"from": "reen_guard_k", "right_arm": "two-bone IK, wrist 16 cm right of and 34 cm "
                                                               "ahead of the hips at hip height, open hand palm down",
                          "ik": rep},
               "props": {"gladius": "sheathed", "scutum": "LeftHand", "pila": "none (thrown)"},
               "notes": ["After the throw: feet and scutum already in the guard, the right arm low in front at "
                         "the end of its follow-through.",
                         "End of pila_throw (0.48), start of draw_sword_post_throw (0.47)."]})
    if save:                     # S1 (0.59): written only when asked (--make-thrown), never on import
        poses.save(P2, "roman")
    return poses.locals_of(B, P2)


@functools.lru_cache(maxsize=1)
def thrown_locals():
    """pila_thrown from the pose library (it also carries the 0.55 head pass); solved only if it is missing."""
    if os.path.exists(poses.path("roman", "pila_thrown")):
        return pose_locals("pila_thrown")
    return make_pila_thrown()


# --------------------------------------------------------------------------- the hand path
def src_track():
    c = gp.Clip(SRC_GLB, B)
    out = {}
    for f in range(86, 120):
        g = B.globals(c, f / FPS)
        out[f] = (rel(g, "RightHand_d")[:3, 3], gp._ortho(rel(g, "RightHand")[:3, :3]))
    return out


@functools.lru_cache(maxsize=1)
def track():
    """S1 (0.59): the march draw's hand track, read on first use (not on import)."""
    return src_track()


@functools.lru_cache(maxsize=1)
def blade_dir():
    """Guard -> point of the gladius, in the hand's frame (read from the prop on first use)."""
    gm = gp.model_points(GLADIUS_GLB)
    xf = gp.prop_xf("gladius", gm.min(0), gm.max(0))
    return gp._n(xf[:3, :3] @ np.array([0.0, -1.0, 0.0]))


def __getattr__(name):           # the old module-level names, now lazy (PEP 562)
    if name == "TRACK":
        return track()
    if name == "BLADE_DIR":
        return blade_dir()
    if name == "THROWN":
        return thrown_locals()
    raise AttributeError(name)
GRIP_F, CLEAR_F, GUARD_F = 88, 102, 118
# the march draw's fist rises past the chest of a man leaning into the march; standing upright the
# chest is further forward, so the hand comes up 9 cm further in front once off the hilt
PULL_OUT = np.array([0.0, 0.0, 0.09])
PULL_IN_DEG = -12.0


def track_at(f):
    """Interpolated (wrist pos, hand rot) relative to the hips at fractional source frame f."""
    a = int(math.floor(f))
    TRACK = track()
    b = min(a + 1, max(TRACK))
    w = f - a
    pa, ra = TRACK[a]
    pb, rb = TRACK[b]
    q = slerp(gp.mat_quat(ra), gp.mat_quat(rb), w)
    return (1 - w) * pa + w * pb, gp.quat_mat(q)


def rel_of_pose(loc):
    g = G(loc)
    return rel(g, "RightHand_d")[:3, 3], gp._ortho(rel(g, "RightHand")[:3, :3])


def mix_rel(a, b, w):
    q = slerp(gp.mat_quat(a[1]), gp.mat_quat(b[1]), w)
    return (1 - w) * a[0] + w * b[0], gp.quat_mat(q)


def hand_path(start_rel, end_rel, n, k_grip, k_clear, k_guard):
    """Wrist/hand relative to the hips for frames 0..n-1."""
    TRACK = track()
    clear_rel = (TRACK[CLEAR_F][0] + PULL_OUT, gp.quat_mat(gp.q_axis(Y, math.radians(PULL_IN_DEG))) @ TRACK[CLEAR_F][1])
    out = []
    for k in range(n):
        if k <= k_grip:
            out.append(mix_rel(start_rel, TRACK[GRIP_F], smooth(k / k_grip)))
        elif k <= k_clear:
            f = GRIP_F + (CLEAR_F - GRIP_F) * (k - k_grip) / (k_clear - k_grip)
            p_, r_ = track_at(f)
            # the point swings in behind him as it comes out (the march draw's point ends 0.45 m
            # out to the side, the neighbour's place in a standing line)
            r_ = gp.quat_mat(gp.q_axis(Y, math.radians(PULL_IN_DEG * smooth((k - k_grip) / (k_clear - k_grip))))) @ r_
            out.append((p_ + PULL_OUT * smooth((k - k_grip) / 4.0), r_))
        elif k <= k_guard:
            # the point turns forward under the hand (in the body's side plane, never out to the
            # side: the neighbour stands 0.45 m away), the fist drops to the guard
            u = smooth((k - k_clear) / (k_guard - k_clear))
            pc, rc = clear_rel
            pe, re = end_rel
            dc, de = rc @ blade_dir(), re @ blade_dir()
            fc, fe = math.atan2(dc[1], dc[2]), math.atan2(de[1], de[2])
            if fe < fc:                       # through "down": the angle grows from back-down to forward
                fe += 2 * math.pi
            fi = fc + u * (fe - fc)
            xi = (1 - u) * dc[0] + u * de[0]
            ryz = math.sqrt(max(0.0, 1.0 - xi * xi))
            d = gp._n(np.array([xi, ryz * math.sin(fi), ryz * math.cos(fi)]))
            Rk = gp.quat_mat(gp._arc(gp._n(dc), d)) @ rc
            R1 = gp.quat_mat(gp._arc(gp._n(dc), gp._n(de))) @ rc
            Q = re @ R1.T
            qq = gp.mat_quat(Q)
            ang = 2 * math.atan2(np.linalg.norm(qq[:3]), qq[3])
            sgn = 1.0 if np.dot(qq[:3], de) >= 0 else -1.0
            Rk = gp.quat_mat(gp.q_axis(d, sgn * u * ang)) @ Rk
            out.append(((1 - u) * pc + u * pe + np.array([0.0, 0.06, 0.04]) * math.sin(math.pi * u), Rk))
        else:
            out.append(end_rel)
    return out


# --------------------------------------------------------------------------- feet
def step(T0, T1, s, lift=0.07):
    """A foot's 4x4 global on its way from T0 to T1 (s 0..1): lifted in an arc, landing flat."""
    w = smooth(s)
    M = np.eye(4)
    M[:3, 3] = (1 - w) * T0[:3, 3] + w * T1[:3, 3]
    M[1, 3] += lift * math.sin(math.pi * min(1.0, max(0.0, s)))
    q = slerp(gp.mat_quat(gp._ortho(T0[:3, :3])), gp.mat_quat(gp._ortho(T1[:3, :3])), w)
    M[:3, :3] = gp.quat_mat(q)
    return M


# --------------------------------------------------------------------------- one draw
def arm_to(L, side, wrist_world, hand_world, pole, prev=None, twist=None):
    """Two-bone IK of one arm. prev = (forearm twist, upper-arm roll) of the frame before: the search
    stays within 30 degrees of it in 5-degree steps, so the twist does not jump between solutions."""
    P = poses.new("f")
    P["bones"] = poses.from_locals(B, L)
    if twist is not None:                # a planned forearm twist: search only close to it
        ro = prev[1] if prev is not None else 0
        twists = [t for t in range(int(round(twist / 5.0)) * 5 - 15, int(round(twist / 5.0)) * 5 + 16, 5)
                  if -90 <= t <= 90] or [int(max(-90, min(90, twist)))]
        rolls = range(int(ro) - 45, int(ro) + 46, 5)
    elif prev is None:
        rolls, twists = range(-180, 180, 15), range(-90, 91, 15)
    else:
        tw, ro = prev
        twists = [t for t in range(int(tw) - 30, int(tw) + 31, 5) if -90 <= t <= 90] or [int(tw)]
        rolls = range(int(ro) - 30, int(ro) + 31, 5)
    P2, rep = poses.reach(B, P, side, wrist_world, hand_world, pole=pole, limits=LIM,
                          rolls=rolls, twists=twists, w_pole=400.0)
    return poses.locals_of(B, P2), rep


ARM_KEY_BONES = ["RightArm", "RightForeArm", "RightHand_d", "RightHand"]


def hermite_quats(times, keys, t):
    """Smooth curve through unit quaternions `keys` at `times` (Catmull-Rom tangents, zero at both
    ends), evaluated at t. Component-wise on one hemisphere, then normalised."""
    if t <= times[0]:
        return keys[0]
    if t >= times[-1]:
        return keys[-1]
    i = max(j for j in range(len(times) - 1) if times[j] <= t)
    t0, t1 = times[i], times[i + 1]
    h = t1 - t0

    def tan(j):
        if j == 0 or j == len(times) - 1:
            return np.zeros(4)
        return (keys[j + 1] - keys[j - 1]) / (times[j + 1] - times[j - 1])
    u = (t - t0) / h
    h00, h10, h01, h11 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2
    q = h00 * keys[i] + h10 * h * tan(i) + h01 * keys[i + 1] + h11 * h * tan(i + 1)
    return q / np.linalg.norm(q)


def draw_frames(start, end, n, k_grip, k_clear, k_guard, steps, body_w):
    """Frames of a draw from `start` to `end` locals. steps: [(side, k0, k1)]; body_w(k) 0..1.

    The right arm is keyed, not solved every frame: two-bone IK puts the wrist on the hand path at a
    few key frames (the grip on the sheathed hilt, every other frame of the pull along the sheath,
    the point turning down, the guard), and the arm's local rotations run through the keys on a
    smooth curve, so the forearm's twist never jumps between two IK solutions."""
    path = hand_path(rel_of_pose(start), rel_of_pose(end), n, k_grip, k_clear, k_guard)
    f0, f1 = feet_of(start), feet_of(end)
    body = []
    for k in range(n):
        wb = body_w(k)
        L = blend(start, end, wb)
        wf = smooth(k / k_grip)          # the fist closes on the way to the hilt
        Lf = blend(start, end, wf, bones=FINGERS_R)
        for nm in FINGERS_R:
            L[B.names[nm]] = Lf[B.names[nm]]
        targets = {}
        for side in ("L", "R"):
            T = f0[side]
            for s_, a, b in steps:
                if s_ == side:
                    T = step(f0[side], f1[side], (k - a) / (b - a)) if k > a else f0[side]
            targets[side] = T
        plant_feet(L, targets)
        body.append(L)
    # after the clear the point turns forward through "down" beside the right thigh (hand_path), keyed
    # every third frame; each key's IK is free (the twist that keeps the wrist in its range)
    k_up, k_fwd = k_clear + round(0.4 * (k_guard - k_clear)), k_clear + round(2 * (k_guard - k_clear) / 3)
    VIA_DIRS = {k_up: np.array([0.02, 0.95, -0.3]), k_fwd: np.array([-0.15, 0.55, 0.82])}
    end_q = [np.asarray(end[B.names[bn]][1], float) for bn in ARM_KEY_BONES]
    clear_q = None
    keyf = [k_grip, k_grip + round(0.5 * (k_clear - k_grip)), k_clear]
    DOWN = os.environ.get("DRAW_VIA", "down") == "down"
    GUARD_TWIST = 77.7
    if DOWN:     # one key: the point hangs down beside the right thigh, the fist halfway to the guard
        VIA_DIRS[k_up] = np.array([0.08, -0.97, 0.22])
        VIA_DIRS[k_fwd] = np.array([-0.05, -0.45, 0.89])
        keyf = keyf + [k_up, k_fwd]
    elif os.environ.get("DRAW_VIA"):
        keyf = sorted(set(keyf + [k_up, k_fwd][:int(os.environ["DRAW_VIA"])]))
    times, kq = [0], [[np.asarray(start[B.names[b]][1], float) for b in ARM_KEY_BONES]]
    elbow, prev, worst = G(start)[B.names["RightForeArm"]][:3, 3], None, 0.0
    for k in keyf:
        g = G(body[k])
        Hm = g[B.names["Hips"]]
        p, r = path[k]
        if k == k_up and DOWN:
            p = 0.5 * (path[k_clear][0] + path[-1][0]) + np.array([0.03, 0.0, 0.04])
        elif k == k_up:      # the fist stays up by the shoulder while the point comes up over the elbow
            p = path[k_clear][0] + np.array([0.0, 0.05, 0.0])
        if k == k_fwd and DOWN:
            p = 0.25 * path[k_clear][0] + 0.75 * path[-1][0] + np.array([-0.02, 0.0, 0.03])
        elif k == k_fwd:     # halfway down to the guard, the point forward and a little up
            p = 0.5 * (path[k_clear][0] + np.array([0.0, 0.05, 0.0]) + path[-1][0]) + np.array([0.0, 0.03, 0.05])
        W = (Hm @ np.append(p, 1.0))[:3]
        if k <= k_clear:
            L, rep = arm_to(body[k], "R", W, gp._ortho(Hm[:3, :3]) @ r, elbow, prev)
        else:
            # the point goes up past the right shoulder and over forward; the path fixes only where
            # the point goes, the fist's roll about the blade and the forearm's twist are the ones
            # closest to an even turn from the clear to the guard
            u = (k - k_clear) / (k_guard - k_clear)
            u_prev = (times[-1] - k_clear) / (k_guard - k_clear)
            u = u - u_prev
            ref = clear_q if k == k_up else end_q        # rising: like the clear; coming down: like the guard
            if DOWN:
                ref = [slerp(clear_q[j], end_q[j], 0.5 if k == k_up else 0.75) for j in range(len(ARM_KEY_BONES))]
            d = gp._n(VIA_DIRS[k])
            r0 = gp.quat_mat(gp._arc(gp._n(r @ blade_dir()), d)) @ r
            best = None
            for a in range(-180, 180, 10 if DOWN else 20):
                rr = gp.quat_mat(gp.q_axis(d, math.radians(a))) @ r0
                if DOWN:     # the forearm turns over evenly from the clear's twist to the guard's
                    L_, rep_ = arm_to(body[k], "R", W, gp._ortho(Hm[:3, :3]) @ rr, elbow, prev,
                                      twist=prev[0] + u * (GUARD_TWIST - prev[0]) / max(1e-6, 1 - u_prev))
                else:
                    L_, rep_ = arm_to(body[k], "R", W, gp._ortho(Hm[:3, :3]) @ rr, elbow, prev)
                dev = sum(math.degrees(2 * math.acos(min(1.0, abs(float(gp._n(np.asarray(L_[B.names[bn]][1], float)) @ gp._n(ref[j]))))))
                          ** 2 for j, bn in enumerate(ARM_KEY_BONES))
                c = sum(v * v for v in rep_["over_deg"].values()) + (1.0 if DOWN else 0.3) * dev
                if best is None or c < best[0]:
                    best = (c, L_, rep_)
            _, L, rep = best
        if k == k_clear:
            clear_q = [np.asarray(L[B.names[bn]][1], float) for bn in ARM_KEY_BONES]
        prev = (rep["forearm_twist_deg"], rep["upper_arm_roll_deg"])
        worst = max(worst, rep["wrist_error_mm"])
        elbow = G(L)[B.names["RightForeArm"]][:3, 3]
        if os.environ.get("DRAW_DEBUG"):
            print("key", k, rep["forearm_twist_deg"], rep["upper_arm_roll_deg"], rep["wrist_error_mm"], rep["over_deg"])
        times.append(k)
        kq.append([np.asarray(L[B.names[b]][1], float) for b in ARM_KEY_BONES])
    times.append(k_guard)
    kq.append([np.asarray(end[B.names[b]][1], float) for b in ARM_KEY_BONES])
    out = []
    for k in range(n):
        L = copy_loc(body[k])
        for j, bn in enumerate(ARM_KEY_BONES):
            ks = [q[j] for q in kq]
            for i in range(1, len(ks)):          # one hemisphere along the curve
                if float(ks[i] @ ks[i - 1]) < 0:
                    ks[i] = -ks[i]
            L[B.names[bn]][1] = list(hermite_quats(times, ks, float(k)))
        out.append(L)
    out[0], out[-1] = copy_loc(start), copy_loc(end)
    return out, worst


def resample(frames, n_out, ease=True):
    """Retime a frame list to n_out frames (eased in and out)."""
    m = len(frames) - 1
    out = []
    for k in range(n_out):
        u = k / (n_out - 1)
        u = smooth(u) * 0.5 + 0.5 * u if ease else u
        f = u * m
        a = int(math.floor(f))
        b = min(a + 1, m)
        out.append(blend(frames[a], frames[b], f - a))
    out[0], out[-1] = copy_loc(frames[0]), copy_loc(frames[-1])
    return out


# --------------------------------------------------------------------------- checks / export
def finish(name, frames, base_pose, label, events, shown, extra=None, side=(0, 10 ** 6)):
    out = os.path.join(CLIPS, f"{name}.glb")
    failed = out[:-4] + ".FAILED.glb"
    for p in (out, failed):
        if os.path.exists(p):
            os.remove(p)
    n = len(frames)
    seconds = (n - 1) / FPS
    gp.write_clip(R.TEMPLATE, out, frames, B, name=name)
    ev = {k: {"frame": int(v), "time_s": round(v / FPS, 4)} for k, v in events.items()}
    ex = {"base_pose": base_pose, "events": ev, "props": {"gladius": "RightHand (shown per events)", "scutum": "LeftHand"},
          "side_clear_m": SIDE_CLEAR}
    ex.update(extra or {})
    gp.set_meta(out, out, name, seconds, True, move=0.0, label=label, extra=ex)
    acc = gp.check_clip(out, BODY_GLB, "once", props={"gladius": GLADIUS_GLB, "scutum": SCUTUM_GLB}, step=1,
                        prop_frames={"gladius": (shown[0] / FPS, shown[1] / FPS)},
                        accept={"side_clear": SIDE_CLEAR, "side_from": side[0] / FPS, "side_to": side[1] / FPS})
    print("ACCEPT:", name, "OK" if acc["ok"] else "FAIL", acc["fails"], flush=True)
    if not acc["ok"]:
        os.replace(out, failed)
    with open(os.path.join(PREV, f"{name}_check.json"), "w", encoding="utf-8") as fh:
        json.dump({"summary": {"clip": os.path.basename(out if acc["ok"] else failed), "seconds": seconds,
                               "events": ev, "accept": acc}}, fh, indent=1, default=str)
    return acc


RELAXED = pose_locals("relaxed")
GUARD = pose_locals("reen_guard_k")
N_DRAW, K_GRIP, K_CLEAR, K_GUARD = 39, 8, 19, 34


def build_draw():
    fr, err = draw_frames(RELAXED, GUARD, N_DRAW, K_GRIP, K_CLEAR, K_GUARD,
                          steps=[("L", 5, 14), ("R", 15, 25)], body_w=lambda k: smooth((k - 3) / 28.0))
    return fr, err


def build(name):
    if name == "draw_sword":
        fr, err = build_draw()
        return finish(name, fr, {"start": "relaxed", "end": "reen_guard_k"}, "Draw the gladius",
                      {"sheathed_hilt_hide": K_GRIP, "gladius_show": K_GRIP, "guard": N_DRAW - 1},
                      (K_GRIP, N_DRAW - 1), {"ik_wrist_error_mm": err}, side=(K_CLEAR + 2, N_DRAW))
    if name == "draw_sword_post_throw":
        # one frame longer than the draw from relaxed: the body still settles from the throw
        fr, err = draw_frames(thrown_locals(), GUARD, N_DRAW + 1, K_GRIP, K_CLEAR, K_GUARD + 1, steps=[],
                              body_w=lambda k: smooth(k / 20.0))
        return finish(name, fr, {"start": "pila_thrown", "end": "reen_guard_k"}, "Draw the gladius after the throw",
                      {"sheathed_hilt_hide": K_GRIP, "gladius_show": K_GRIP, "guard": N_DRAW},
                      (K_GRIP, N_DRAW), {"ik_wrist_error_mm": err}, side=(K_CLEAR + 2, N_DRAW + 1))
    if name == "sheathe":
        fr, err = build_draw()
        back = [copy_loc(f) for f in fr[::-1]]      # the draw played backwards, same timing
        n = len(back)
        k_hide = n - 1 - K_GRIP
        k_side = n - 1 - (K_CLEAR + 2)    # the side rule holds until the point is back at the sheath line
        head = "Head_d" if "Head_d" in B.names else "Head"
        for k in range(1, n - 1):        # he looks down at the sheath while the point goes in
            b = R.bump(k / (n - 1), 0.35, 0.85)
            if b:
                R.rotw(back[k], "Neck", X, 10.0 * b)
                R.rotw(back[k], head, X, 8.0 * b)
                R.rotw(back[k], head, Y, -10.0 * b)
        return finish(name, back, {"start": "reen_guard_k", "end": "relaxed"}, "Sheathe the gladius",
                      {"gladius_hide": k_hide, "sheathed_hilt_show": k_hide}, (0, k_hide), {"ik_wrist_error_mm": err},
                      side=(0, k_side))
    raise SystemExit(f"unknown clip {name}")


ALL = ["draw_sword", "draw_sword_post_throw", "sheathe"]

if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    if "--make-thrown" in argv:  # re-solve pila_thrown and save it (run head_forward.py after: it adds the 0.55 head pass)
        make_pila_thrown(save=True)
        if "--clips" not in argv:
            raise SystemExit(0)
    want = argv[argv.index("--clips") + 1].split(",") if "--clips" in argv else ALL
    res = {nm: build(nm) for nm in want}
    print("SUMMARY:", json.dumps({k: {"ok": v["ok"], "lint": v["lint_proxy"]["warnings"],
                                      "gladius_mm": v.get("gladius_in_body_mm"), "scutum_mm": v.get("scutum_in_body_mm"),
                                      "side": v.get("gladius_side_m"), "gap": v.get("gladius_scutum_gap_mm"),
                                      "fails": v["fails"]} for k, v in res.items()}))
