"""Hastatus relaxed state (Cascadeur Lite 0.46): standing easy, shouting, marching.

State 1 of the soldier (sword sheathed on the right hip, scutum carried in the left fist at the side,
right hand empty or holding two pila). Built in numpy on the game body, no Blender:

  relaxed_idle_a..d   loops of 4.0 / 4.6 / 5.2 / 5.8 s on the library pose `relaxed`: breathing,
                      the weight moving between the feet, the head looking about, small drifts of
                      the arms. Every layer is a whole number of sine periods over the clip, so the
                      first and last frames are the pose itself; the four lengths share no common
                      beat, and each variant moves differently (a: weight on the right leg, b: looks
                      around, c: shifts the scutum's grip, d: rolls the shoulders and the neck).
  relaxed_shout_a..c  ~1.5 s, once, from and back to `relaxed`: a: chest out, head up, right fist
                      raised; b: leans in and lifts the scutum; c: fist pumped overhead twice.
  march_walk / march_run
                      the legs, hips and trunk of the pack's march walk / run, the arms of the
                      library pose `march_carry` (scutum at the side, the right arm swinging
                      against the legs). extras.move is the planted foot's speed.
  *_pila              the same with two pila upright in the right fist (library pose `pila_carry`;
                      for the idles and shouts `relaxed_pila`, the relaxed stance with that fist).

The feet of the idles and shouts are held where the base pose puts them by a two-bone leg IK; the
march loops keep the walk's / run's own feet. Each clip goes through gamepack.check_clip with the
scutum seated by the props.gd rule (the gladius is sheathed: not checked) and a pila check (butt off
the floor, shafts out of the body). A clip that fails is written as <clip>.FAILED.glb.

    python build_hastatus_relaxed.py [--clips relaxed_idle_a,march_walk,...]
"""
import os
import sys
import json
import math

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(PACK))
from cascadeur_lite import gamepack as gp, poses, fallfix  # noqa: E402

BODY_GLB = os.path.join(PACK, "game_body", "body.glb")
SCUTUM_GLB = os.path.join(PACK, "props", "prop_02_LOD0.glb")
CLIPS = os.path.join(PACK, "clips_glb")
PREV = os.path.join(PACK, "previews")
WALK_GLB = os.path.join(CLIPS, "walk_march_inplace.glb")
RUN_GLB = os.path.join(CLIPS, "run.glb")
TEMPLATE = os.path.join(CLIPS, "idle.glb")
FPS = gp.FPS

B = gp.Body(BODY_GLB)
LIM = gp.Limits(B)
X, Y, Z = np.eye(3)
PILUM_LEN = 2.0          # m, butt to point (Polybius' pilum: about 2 m with the iron)
PILUM_GRIP = 0.42        # m from the butt, pila_carry.carry_axis
PILUM_R = 0.012          # m, the two shafts side by side, one capsule
LEGS = {"L": ("LeftUpLeg", "LeftLeg", "LeftFoot"), "R": ("RightUpLeg", "RightLeg", "RightFoot")}
ARM_BONES = {s: {n for n in B.descendants(s + "Shoulder") if n} for s in ("Left", "Right")}


# --------------------------------------------------------------------------- pose helpers
def G(loc):
    return poses.globals_of(B, loc)


def copy_loc(loc):
    return [[np.array(t, float), np.array(q, float), np.array(s, float)] for t, q, s in loc]


def rotw(loc, bone, axis, deg, g=None):
    """Turn `bone` by `deg` about a body-space axis at its joint (children follow)."""
    if abs(deg) < 1e-6:
        return
    g = g if g is not None else G(loc)
    i = B.names[bone]
    R = gp.quat_mat(gp.q_axis(axis, math.radians(deg))) @ gp._ortho(g[i][:3, :3])
    poses._set_global_rot(B, loc, g, i, R)


def flex(loc, side, deg):
    """Close (+) or open (-) an elbow about its own hinge (the plane of the upper arm and forearm)."""
    fa = poses.ARM[side][1]
    i = B.names[fa]
    fl, _ab, tw = LIM.angles(fa, loc[i][1])
    loc[i][1] = poses._elbow_q(LIM, fa, fl + deg, tw)


def slerp(a, b, w):
    a, b = gp._n(a), gp._n(b)
    if a @ b < 0:
        b = -b
    d = float(np.clip(a @ b, -1.0, 1.0))
    if d > 0.9995:
        return gp._n(a + w * (b - a))
    th = math.acos(d)
    return gp._n((math.sin((1 - w) * th) * a + math.sin(w * th) * b) / math.sin(th))


def blend(la, lb, w, bones=None):
    out = copy_loc(la)
    idx = range(len(la)) if bones is None else [B.names[n] for n in bones]
    for i in idx:
        out[i][0] = (1 - w) * np.asarray(la[i][0]) + w * np.asarray(lb[i][0])
        out[i][1] = slerp(la[i][1], lb[i][1], w)
    return out


def plant_feet(loc, targets):
    """Two-bone leg IK: ankles back on targets[side] (4x4 globals), the foot's rotation too.
    The knee stays in the plane of its current bend (or the hips' forward when the leg is straight)."""
    for side, (u, k, f) in LEGS.items():
        T = targets[side]
        g = G(loc)
        iu, ik, i_f = B.names[u], B.names[k], B.names[f]
        H, K, A = g[iu][:3, 3], g[ik][:3, 3], g[i_f][:3, 3]
        l1, l2 = np.linalg.norm(K - H), np.linalg.norm(A - K)
        tgt = T[:3, 3]
        d_vec = tgt - H
        d = float(np.clip(np.linalg.norm(d_vec), abs(l1 - l2) + 1e-4, l1 + l2 - 1e-9))
        uu = gp._n(d_vec)
        pole = (K - H) - ((K - H) @ uu) * uu
        if np.linalg.norm(pole) < 0.01:
            fwd = gp._ortho(g[B.names["Hips"]][:3, :3]) @ Z
            pole = fwd - (fwd @ uu) * uu
        vv = gp._n(pole)
        ca = float(np.clip((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d), -1, 1))
        Kn = H + l1 * (ca * uu + math.sqrt(max(0.0, 1 - ca * ca)) * vv)
        poses._set_global_rot(B, loc, g, iu, gp.quat_mat(gp._arc(gp._n(K - H), gp._n(Kn - H))) @ gp._ortho(g[iu][:3, :3]))
        g = G(loc)
        K2, A2 = g[ik][:3, 3], g[i_f][:3, 3]
        poses._set_global_rot(B, loc, g, ik, gp.quat_mat(gp._arc(gp._n(A2 - K2), gp._n(H + d * uu - K2))) @ gp._ortho(g[ik][:3, :3]))
        g = G(loc)
        poses._set_global_rot(B, loc, g, i_f, gp._ortho(T[:3, :3]))
    return loc


def feet_of(loc):
    g = G(loc)
    return {s: g[B.names[f]].copy() for s, (_u, _k, f) in LEGS.items()}


def bump(t, t0, t1):
    """0 outside [t0, t1], a smooth sin^2 hill inside."""
    if t <= t0 or t >= t1:
        return 0.0
    return math.sin(math.pi * (t - t0) / (t1 - t0)) ** 2


def env(u, a=0.28, b=0.72):
    """Shout envelope on u in [0, 1]: smooth in, hold, smooth out (0 at both ends)."""
    if u <= 0 or u >= 1:
        return 0.0
    if u < a:
        x = u / a
    elif u > b:
        x = (1 - u) / (1 - b)
    else:
        return 1.0
    return x * x * (3 - 2 * x)


# --------------------------------------------------------------------------- bases
def base_relaxed_pila(save=False):
    """`relaxed` with the right fist of `pila_carry` (two pila upright at the right side)."""
    R = poses.load("roman", "relaxed")
    PC = poses.load("roman", "pila_carry")
    gpc = G(poses.locals_of(B, PC))
    hand_rot = gp._ortho(gpc[B.names["RightHand"]][:3, :3])
    P = poses.copy_bones(R, PC, poses.finger_bones("R"))
    gr = G(poses.locals_of(B, P))
    off = gpc[B.names["RightHand_d"]][:3, 3] - gpc[B.names["Hips"]][:3, 3]
    wrist = gr[B.names["Hips"]][:3, 3] + off
    P2, rep = poses.reach(B, P, "R", wrist, hand_rot, limits=LIM)
    P2 = dict(P2)
    P2.update({"name": "relaxed_pila", "role": "relaxed_base_pila", "state": "relaxed (1), with pila",
               "source": {"from": "relaxed", "right_arm": "two-bone IK to pila_carry's wrist (relative to the hips) "
                                                          "and fist rotation", "ik": rep},
               "props": {"gladius": "sheathed", "scutum": "LeftHand", "pila": "2 in RightHand (socket +X = point, POINT_UP)"},
               "carry_axis": PC.get("carry_axis"),
               "notes": ["Standing easy with two pila upright in the right fist.",
                         "Base of relaxed_idle_*_pila / relaxed_shout_*_pila (0.46)."]})
    if save:                     # S1 (0.59): written only when asked (--make-bases), never on import
        poses.save(P2, "roman")
    return P2


BASES = {"relaxed": poses.locals_of(B, poses.load("roman", "relaxed"))}
# S1 (0.59): read from the pose library; solved (not saved) only if the file is missing
BASES["relaxed_pila"] = poses.locals_of(B, poses.load("roman", "relaxed_pila")
                                        if os.path.exists(poses.path("roman", "relaxed_pila")) else base_relaxed_pila())
BASES["march_carry"] = poses.locals_of(B, poses.load("roman", "march_carry"))
BASES["pila_carry"] = poses.locals_of(B, poses.load("roman", "pila_carry"))


# --------------------------------------------------------------------------- relaxed idle
IDLE = {
    # seconds, weight shift (m, cycles), breaths, head yaw (deg, cycles), extras
    "a": dict(T=4.0, shift=0.022, shift_k=1, breaths=1, yaw=6.0, yaw_k=1, pitch=2.0, arm=2.0),
    "b": dict(T=4.6, shift=0.012, shift_k=1, breaths=1, yaw=24.0, yaw_k=1, pitch=4.0, arm=1.5, look2=10.0),
    "c": dict(T=5.2, shift=0.016, shift_k=1, breaths=2, yaw=8.0, yaw_k=2, pitch=2.0, arm=2.0, grip=1),
    "d": dict(T=5.8, shift=0.018, shift_k=2, breaths=2, yaw=10.0, yaw_k=1, pitch=3.0, arm=2.5, roll=1),
}


def idle_frames(var, base_name):
    p = IDLE[var]
    T = p["T"]
    n = int(round(T * FPS)) + 1
    base = BASES[base_name]
    feet = feet_of(base)
    out = []
    sgn = -1.0 if var == "a" else 1.0         # a: settles on the right leg first
    for k in range(n):
        t = k / FPS
        u = t / T
        s1 = math.sin(2 * math.pi * p["shift_k"] * u)
        br = math.sin(2 * math.pi * p["breaths"] * u)
        br2 = math.sin(math.pi * p["breaths"] * u) ** 2                     # 0..1, a breath in
        L = copy_loc(base)
        ih = B.names["Hips"]
        shift = sgn * p["shift"] * s1
        L[ih][0] = np.asarray(L[ih][0]) + np.array([shift, -0.35 * abs(shift) - 0.004 * br2, 0.0])
        rotw(L, "Hips", Z, sgn * -1.8 * s1)                                   # pelvis drops on the free side
        rotw(L, "Spine", Z, sgn * 1.2 * s1)                                    # the trunk stays over it
        rotw(L, "Spine1", X, -1.0 * br2)                                       # chest rises as he breathes in
        rotw(L, "Spine2", X, -0.8 * br2 + 0.3 * br)
        yaw = p["yaw"] * math.sin(2 * math.pi * p["yaw_k"] * u + (0.0 if var != "b" else 0.0))
        if p.get("look2"):
            yaw += p["look2"] * math.sin(2 * math.pi * 3 * u)
        pitch = p["pitch"] * math.sin(2 * math.pi * 2 * u) * math.sin(math.pi * u)
        rotw(L, "Neck", Y, 0.4 * yaw)
        rotw(L, "Head_d" if "Head_d" in B.names else "Head", Y, 0.6 * yaw)
        rotw(L, "Head_d" if "Head_d" in B.names else "Head", X, pitch)
        if p.get("roll"):                                                     # d: shoulders roll, neck stretch
            r1 = bump(u, 0.15, 0.45)
            r2 = bump(u, 0.55, 0.85)
            rotw(L, "RightShoulder", X, 6.0 * r1)
            rotw(L, "LeftShoulder", X, 6.0 * r1)
            rotw(L, "Neck", Z, 7.0 * r2)
            rotw(L, "Head_d" if "Head_d" in B.names else "Head", Z, 4.0 * r2)
        arm = p["arm"]
        rotw(L, "RightArm", X, -arm * (math.sin(2 * math.pi * u + 0.6) - math.sin(0.6)))      # the free arm drifts
        rotw(L, "RightForeArm", X, -1.5 * arm * math.sin(4 * math.pi * u))
        rotw(L, "LeftArm", Z, 0.6 * arm * (math.sin(2 * math.pi * u + 1.3) - math.sin(1.3)))
        if p.get("grip"):                                                     # c: hitches the scutum up and lets it settle
            gb = bump(u, 0.35, 0.75)
            rotw(L, "LeftArm", Z, 4.0 * gb)          # out from the thigh first
            rotw(L, "LeftArm", X, -2.0 * gb)
            rotw(L, "LeftForeArm_d", X, -4.0 * gb)
            rotw(L, "Spine2", Z, -1.5 * gb)
        plant_feet(L, feet)
        out.append(L)
    out[-1] = copy_loc(out[0])           # exact seam
    return out, T


# --------------------------------------------------------------------------- shouts
def _peak(base_name, var):
    """The shout's peak pose (locals) on the base."""
    L = copy_loc(BASES[base_name])
    pila = base_name.endswith("pila")
    head = "Head_d" if "Head_d" in B.names else "Head"
    if var in ("a", "c", "c_mid"):
        rotw(L, "Spine1", X, -6.0)          # chest out
        rotw(L, "Spine2", X, -5.0)
        rotw(L, "Neck", X, -8.0)            # head up, mouth open to the sky
        rotw(L, head, X, -10.0)
    else:                                   # b: leans in at the enemy over the board
        rotw(L, "Spine", X, 6.0)
        rotw(L, "Spine1", X, 5.0)
        rotw(L, "Neck", X, -6.0)
        rotw(L, head, X, -6.0)
    g = G(L)
    P = poses.new("peak")
    P["bones"] = poses.from_locals(B, L)
    hips = g[B.names["Hips"]][:3, 3]
    sh_R = g[B.names["RightArm"]][:3, 3]
    hand_rot = gp._ortho(g[B.names["RightHand"]][:3, :3])
    if var == "c_mid":   # between the pumps: the fist at the ear, elbow down
        wr = np.array([sh_R[0] - 0.05, sh_R[1] + 0.12, sh_R[2] + 0.14]) if not pila else \
            g[B.names["RightHand_d"]][:3, 3] + np.array([0.0, 0.12, 0.03])
        P, _ = poses.reach(B, P, "R", wr, None if not pila else hand_rot, limits=LIM)
    elif var in ("a", "c"):
        if pila:   # pila lifted upright high in the fist, the fist's turn kept
            wr = g[B.names["RightHand_d"]][:3, 3] + np.array([0.0, 0.30, 0.06])
            P, _ = poses.reach(B, P, "R", wr, hand_rot, limits=LIM)
        else:      # fist raised above the head
            wr = np.array([sh_R[0] - 0.08, sh_R[1] + (0.48 if var == "a" else 0.55), sh_R[2] + 0.12])
            P, _ = poses.reach(B, P, "R", wr, None, limits=LIM)      # the wrist stays straight on the forearm
    if var == "b":   # scutum lifted forward, the fist at the belt
        gL = g[B.names["LeftHand_d"]][:3, 3]
        wl = gL + np.array([0.10, 0.20, 0.36])
        P, _ = poses.reach(B, P, "L", wl, gp._ortho(g[B.names["LeftHand"]][:3, :3]), limits=LIM)
        if pila:
            wr = g[B.names["RightHand_d"]][:3, 3] + np.array([0.0, 0.10, 0.10])
            P, _ = poses.reach(B, P, "R", wr, hand_rot, limits=LIM)
    return poses.locals_of(B, P)


def shout_frames(var, base_name, seconds=1.5):
    n = int(round(seconds * FPS)) + 1
    base = BASES[base_name]
    feet = feet_of(base)
    peak = _peak(base_name, var)
    if var == "c":       # the fist comes down to the shoulder between the two pumps
        mid = _peak(base_name, "c_mid")
    out = []
    for k in range(n):
        u = k / (n - 1)
        if var == "c":
            w = env(u, 0.14, 0.86)
            pump = math.cos(2 * math.pi * 2 * (u - 0.14) / 0.72) if 0.14 < u < 0.86 else 1.0
            L = blend(base, blend(mid, peak, 0.5 + 0.5 * pump), w)
        else:
            w = env(u)
            L = blend(base, peak, w)
        # life: a small rise on the toes of the voice and a breath out
        ih = B.names["Hips"]
        L[ih][0] = np.asarray(L[ih][0]) + np.array([0.0, -0.012 * w, 0.006 * w if var == "b" else 0.0])
        plant_feet(L, feet)
        out.append(L)
    out[0], out[-1] = copy_loc(base), copy_loc(base)
    return out, (n - 1) / FPS


# --------------------------------------------------------------------------- march
def _clip_locals(glb):
    c = gp.Clip(glb, B)
    return [B.locals_at(c, k / FPS) for k in range(c.n_frames)], c


def foot_speed(frames):
    """Speed (m/s) of the planted foot of an in-place loop: the lower foot's backward glide."""
    v = []
    for k in range(len(frames) - 1):
        g0, g1 = G(frames[k]), G(frames[k + 1])
        low = min(("LeftFoot", "RightFoot"), key=lambda f: g0[B.names[f]][1, 3])
        p0, p1 = g0[B.names[low]][:3, 3], g1[B.names[low]][:3, 3]
        if g0[B.names[low]][1, 3] < 0.12:
            v.append(-(p1[2] - p0[2]) * FPS)
    v = np.array(v)
    return float(np.median(v[v > 0.2])) if (v > 0.2).any() else 0.0


MARCH_ARM_OUT = {"walk": 13.0, "run": 14.0}
MARCH_BACK = {"walk": 0.5, "run": 0.5}       # share of the backswing taken off
_FOOT_MASK = {}


def sole_lows(L):
    """Lowest skin point of each foot (metres), by side."""
    if not _FOOT_MASK:
        dom = np.array([str(x) for x in B.dominant])
        _FOOT_MASK.update({s: np.isin(dom, sorted(B.descendants(f"{n}Foot"))) for s, n in (("L", "Left"), ("R", "Right"))})
    g = G(L)
    return {s: float(B.skin(g, m)[:, 1].min()) for s, m in _FOOT_MASK.items()}


def march_frames(kind, pila):
    src, clip = _clip_locals(WALK_GLB if kind == "walk" else RUN_GLB)
    carry = BASES["pila_carry" if pila else "march_carry"]
    arms = [n for n in ARM_BONES["Left"] | ARM_BONES["Right"] if n]
    keep = set(arms) | {"Scabbard", "SheathedHilt"}
    zs = []
    for L in src:
        g = G(L)
        zs.append(g[B.names["LeftFoot"]][2, 3] - g[B.names["RightFoot"]][2, 3])
    zs = np.array(zs)
    zs = zs / max(1e-6, np.abs(zs).max())
    amp = (14.0, 4.0) if kind == "walk" else (26.0, 7.0)
    out = []
    for k, L0 in enumerate(src):
        L = copy_loc(L0)
        for nm in keep:
            i = B.names.get(nm)
            if i is not None:
                L[i] = [np.array(x, float) for x in carry[i]]
        sw = float(zs[k])                    # +1: left foot forward, the right arm forward
        a = amp[1] if pila else amp[0]
        rotw(L, "RightArm", X, -a * sw)
        if not pila:
            flex(L, "R", (6.0 if kind == "walk" else 25.0) + 0.5 * a * max(0.0, sw))
        if pila:
            rotw(L, "RightArm", Z, -4.0 if kind == "walk" else -12.0)   # the shafts ride out from the thigh and the sheath
        else:
            # 0.58 (spec 053 item 2): the empty right fist swung through the hip, the thigh and the
            # sheathed gladius (forearm skin across them); the arm hangs out from the body a little
            # and swings back only half as far as forward (the backswing went through the sheath)
            rotw(L, "RightArm", Z, -MARCH_ARM_OUT[kind])
            if sw < 0:
                rotw(L, "RightArm", X, -MARCH_BACK[kind] * a * sw)
        rotw(L, "LeftArm", X, 0.25 * a * sw)            # the scutum swings a little against it
        if kind == "run":
            rotw(L, "LeftArm", Z, 6.0)                  # and rides out from the thigh
        # 0.58 (spec 053 item 2): the walk source's chest (Spine1, Spine2) leaned and turned past
        # joint_limits.gd: held inside the table
        for sb in ("Spine1", "Spine2"):
            i = B.names[sb]
            L[i][1] = LIM.clamp(sb, L[i][1], margin=0.5)
        # the run's heel strike had the toes up to 66 deg off the shin, 46 past the table: each ankle
        # is held inside it (the heel-to-toe roll stays, smaller); the toes come down with it, so a
        # foot whose sole would go lower than before is lifted back to its old low point by the leg IK
        low0 = sole_lows(L)
        for fb in ("LeftFoot", "RightFoot"):
            i = B.names[fb]
            L[i][1] = LIM.clamp(fb, L[i][1], margin=1.0)
        low1 = sole_lows(L)
        if any(low1[s] < low0[s] - 1e-4 for s in "LR"):
            g = G(L)
            T = {}
            for s, fb in (("L", "LeftFoot"), ("R", "RightFoot")):
                T[s] = g[B.names[fb]].copy()
                T[s][1, 3] += max(0.0, low0[s] - low1[s])
            plant_feet(L, T)
        poses.hinge_legs(B, LIM, L)            # knees as hinges (the walk's right knee ran 30 deg over)
        out.append(L)
    out[-1] = copy_loc(out[0])
    out = arm_clear(out, pila)
    return out, clip, foot_speed(src)


# 0.58 (spec 053 item 2): where the swinging right forearm still brushed the sheath, the hilt or the
# thigh (with pila: or the shafts touched the body), the arm is turned out from the body by the least angle that clears it, in those frames only,
# eased in and out over the frames around them (the swing itself and its timing stay as they are)
_ARM_SETS = None


def _arm_sets():
    global _ARM_SETS
    if _ARM_SETS is None:
        fore = B.descendants("RightForeArm") | B.descendants("RightForeArm_d")
        near = B.descendants("RightArm") | B.descendants("RightShoulder")
        dom = np.array([str(x) for x in B.dominant])
        arm = np.isin(dom, sorted(fore))
        keep = ~np.isin(dom, sorted(near))
        idx = np.flatnonzero(arm)
        remap = -np.ones(len(dom), int)
        remap[idx] = np.arange(len(idx))
        edges = remap[gp.mesh_edges(B.tris[arm[B.tris].all(1)])]
        _ARM_SETS = (idx, edges, keep[B.tris].all(1))
    return _ARM_SETS


def arm_hits(L):
    """Right forearm/hand skin edges crossing the rest of the body (count)."""
    idx, edges, kt = _arm_sets()
    V, N = B.skin(G(L), normals=True)
    return gp.prop_cross_depth(V, N, B.tris, kt, V[idx], edges)[2]


def arm_clear(frames, pila=False, step=3.0, most=36.0, ease=4):
    n = len(frames) - 1                       # the loop: the last frame is the first
    extra = np.zeros(n)

    def hit(L):                               # with pila: the shafts in the fist must stay off the body too
        return arm_hits(L) or (pila and pila_pen(G(L))[0] > 0.0)

    def turned(L, e):
        L = copy_loc(L)
        rotw(L, "RightArm", Z, -e)
        return L
    for k in range(n):
        e = 0.0
        while e < most and hit(turned(frames[k], e)):
            e += step
        extra[k] = e
    for _ in range(4):
        sm = np.zeros(n)
        for k in range(n):
            for d in range(-ease, ease + 1):
                w = math.cos(0.5 * math.pi * abs(d) / (ease + 1)) ** 2
                sm[k] = max(sm[k], w * extra[(k + d) % n])
        out = [turned(frames[k], sm[k]) for k in range(n)]
        bad = [k for k in range(n) if hit(out[k])]
        if not bad:
            break
        for k in bad:
            extra[k] = min(most, max(extra[k], sm[k]) + step)
    out.append(copy_loc(out[0]))
    ARM_CLEAR_LOG.append([round(float(x), 1) for x in sm])
    return out


ARM_CLEAR_LOG = []


# --------------------------------------------------------------------------- checks
_PILA_SKIP = None


def pila_pen(g):
    """How far (m) the pilum shafts in the right fist go into the skin (negative: clearance), and where."""
    global _PILA_SKIP
    if _PILA_SKIP is None:
        _PILA_SKIP = np.isin(B.dominant, sorted(B.descendants("RightHand_d") | B.descendants("RightHand")))
    skip = _PILA_SKIP
    V = B.skin(g)[~skip]
    Rh = gp._ortho(g[B.names["RightHand"]][:3, :3])
    d = Rh @ X
    grip = g[B.names["RightHand"]][:3, 3] + 0.04 * (Rh @ Y)
    butt, point = grip - PILUM_GRIP * d, grip + (PILUM_LEN - PILUM_GRIP) * d
    ab = point - butt
    tt = np.clip((V - butt) @ ab / (ab @ ab), 0, 1)
    dist = np.linalg.norm(V - (butt + tt[:, None] * ab), axis=1)
    j = int(np.argmin(dist))
    return PILUM_R - float(dist[j]), str(B.dominant[~skip][j]), float(min(butt[1], point[1]))


def pila_check(glb):
    c = gp.Clip(glb, B)
    worst_pen, butt_min, where = -1.0, 9.0, None
    for k in range(c.n_frames):
        pen, at, low = pila_pen(B.globals(c, k / FPS))
        butt_min = min(butt_min, low)
        if pen > worst_pen:
            worst_pen, where = pen, at
    rep = {"pila_in_body_mm": round(1000 * max(0.0, worst_pen), 1), "pila_nearest_bone": where,
           "pila_clearance_mm": round(-1000 * worst_pen, 1), "pila_lowest_end_m": round(butt_min, 3)}
    fails = []
    if worst_pen > gp.ACCEPT["prop_depth"]:
        fails.append(f"pila {1000 * worst_pen:.0f} mm into the body ({where})")
    if butt_min < gp.FLOOR:
        fails.append(f"pila end {1000 * (gp.FLOOR - butt_min):.0f} mm under the floor")
    return rep, fails


def finish(name, frames, seconds, kind, move, label, base_pose, pila, extra=None):
    out = os.path.join(CLIPS, f"{name}.glb")
    failed = out[:-4] + ".FAILED.glb"
    for p in (out, failed):
        if os.path.exists(p):
            os.remove(p)
    gp.write_clip(TEMPLATE, out, frames, B, name=name)
    ex = {"state": "relaxed", "carry": "pila" if pila else "empty",
          "props": {"gladius": "sheathed", "scutum": "LeftHand", "pila": "2 in RightHand" if pila else None}}
    if base_pose:
        ex["base_pose"] = base_pose
    ex.update(extra or {})
    gp.set_meta(out, out, name, seconds, kind != "loop", move=move, label=label, extra=ex)
    if name.startswith("march_"):
        # 0.58: the chest is now held inside the joint table, which turned it under the head: the
        # head pass of 0.55 (head_forward.py) runs here as well, so a rebuild needs no second step
        fallfix.head_forward_clip(out, B, limits=LIM)
    acc = gp.check_clip(out, BODY_GLB, kind, props={"scutum": SCUTUM_GLB}, step=1)
    if pila:
        pr, pf = pila_check(out)
        acc.update(pr)
        acc["fails"] += pf
        acc["ok"] = not acc["fails"]
    print("ACCEPT:", name, "OK" if acc["ok"] else "FAIL", acc["fails"], flush=True)
    if not acc["ok"]:
        os.replace(out, failed)
    with open(os.path.join(PREV, f"{name}_check.json"), "w", encoding="utf-8") as fh:
        json.dump({"summary": {"clip": os.path.basename(out if acc["ok"] else failed), "seconds": seconds,
                               "kind": kind, "move": move, "accept": acc}}, fh, indent=1, default=str)
    return acc


LABELS = {"a": "weight on one leg", "b": "looks around", "c": "shifts the scutum", "d": "rolls the shoulders"}
SHOUTS = {"a": "chest out, fist raised", "b": "leans in, scutum up", "c": "fist pumped twice"}


def build(name):
    pila = name.endswith("_pila")
    core = name[:-5] if pila else name
    if core.startswith("relaxed_idle_"):
        v = core[-1]
        base = "relaxed_pila" if pila else "relaxed"
        fr, T = idle_frames(v, base)
        return finish(name, fr, T, "loop", 0.0, f"Standing easy, {LABELS[v]}" + (", pila" if pila else ""),
                      base, pila, {"desync": {"variant": v, "period_s": T}})
    if core.startswith("relaxed_shout_"):
        v = core[-1]
        base = "relaxed_pila" if pila else "relaxed"
        fr, T = shout_frames(v, base)
        return finish(name, fr, T, "once", 0.0, f"Shout, {SHOUTS[v]}" + (", pila" if pila else ""), base, pila)
    if core in ("march_walk", "march_run"):
        kind = core.split("_")[1]
        fr, clip, v = march_frames(kind, pila)
        T = (len(fr) - 1) / FPS
        return finish(name, fr, T, "loop", round(v, 3), ("March, walk" if kind == "walk" else "March, run")
                      + (", pila" if pila else ""), None, pila,
                      {"base_upper": "pila_carry" if pila else "march_carry",
                       "source_legs": os.path.basename(WALK_GLB if kind == "walk" else RUN_GLB)})
    raise SystemExit(f"unknown clip {name}")


ALL = [f"relaxed_idle_{v}" for v in "abcd"] + [f"relaxed_shout_{v}" for v in "abc"] + ["march_walk", "march_run"]
ALL = ALL + [n + "_pila" for n in ALL]

if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    want = ALL
    if "--make-bases" in argv:   # re-solve relaxed_pila and save it to the pose library
        base_relaxed_pila(save=True)
    if "--clips" in argv:
        want = argv[argv.index("--clips") + 1].split(",")
    res = {}
    for nm in want:
        res[nm] = build(nm)
    print("SUMMARY:", json.dumps({k: {"ok": v["ok"], "lint": v["lint_proxy"]["warnings"],
                                      "scutum_mm": v.get("scutum_in_body_mm"), "feet_min": v["feet_min_m"],
                                      "pila_mm": v.get("pila_in_body_mm"), "fails": v["fails"]} for k, v in res.items()}, indent=0))
