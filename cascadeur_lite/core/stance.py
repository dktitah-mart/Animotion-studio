"""0.15: a living combat stance (no Blender needed).

A guard pose held still reads as a statue. A fighter waiting for a blow breathes fast,
moves his weight from foot to foot, bounces a little in the knees, and his guard hand
drifts; when the other man winds up he answers before the blow lands: the shield comes up
and forward toward the threat, the weight goes back and down, the chin drops.

make_idle(pose, start, end) turns one library pose (root space, facing -Y, 0.9 m legs)
into one key per frame of that. Both feet stay planted where the pose puts them (and on
the floor: a foot the pose leaves hanging, out of the leg's reach, is put down and the
hips lowered so the leg reaches it). react_at: the frame the fighter sees the wind-up
(the attacker's anticipation start plus a reaction time of ~0.2 s); react: "shield"
(shield up and forward) or "evade" (weight back and to the side, the guard pulled in).
"""
import copy
import math

import numpy as np

from . import animjson as aj

SOLE = 0.04          # a foot's point height when it stands flat (the library's convention)
REACH = 0.965        # hip to foot at most this share of the leg (the knee keeps a bend)


def _smooth(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


GUARD_CROUCH = 0.02  # 0.28: m (0.9 m leg) the hips sit below the reach in a combat stance


def plant(pose, leg_length=0.9, hip_half=0.1, crouch=0.0):
    """The pose with both feet on the floor and in the legs' reach: a foot above SOLE is
    put down, and the hips (with the body above them) go down until each leg reaches.
    crouch (0.28): metres more, so the straighter leg keeps a bend (both knees give)."""
    p = copy.deepcopy(pose)
    P = {k: np.asarray(v, float) for k, v in p["p"].items()}
    for s in "LR":
        e = "foot_" + s
        if e in P and P[e][2] > SOLE + 0.005:
            P[e][2] = SOLE
    drop = 0.0
    h = P["hips"]
    for s in "LR":
        e = "foot_" + s
        if e not in P:
            continue
        hip = h + np.array([hip_half if s == "L" else -hip_half, 0, 0])
        ankle = P[e] + np.array([0, 0, 0.045])
        d = ankle - hip
        horiz = math.hypot(d[0], d[1])
        L = leg_length * REACH
        if np.linalg.norm(d) > L:
            need = hip[2] - (ankle[2] + math.sqrt(max(L * L - horiz * horiz, 0.0)))
            drop = max(drop, need)
    drop += float(crouch) * leg_length / 0.9
    if drop > 0:
        for k in P:
            if not k.startswith("foot"):
                P[k] = P[k] - np.array([0, 0, drop])
        for k, v in (p.get("pole") or {}).items():
            if k.startswith("arm"):
                p["pole"][k] = [v[0], v[1], v[2] - drop]
            else:
                p["pole"][k] = [v[0], v[1], v[2] - drop * 0.5]
    p["p"] = {k: [round(float(x), 5) for x in v] for k, v in P.items()}
    p["_drop"] = round(drop, 4)
    return p


def make_idle(pose, start=1, end=60, fps=30, seed=0, react_at=None, react="shield",
              react_frames=8, leg_length=0.9, intensity=1.0):
    """One key per frame of a living combat stance from `pose` (a library pose dict: "p",
    "pole"; root space, facing -Y). Returns {"keys": [...], "planted": drop, ...} in root
    space; animjson.pose_to_world puts each key in the world."""
    rng = np.random.default_rng(seed)
    base = plant(pose, leg_length, crouch=GUARD_CROUCH)
    P0 = {k: np.asarray(v, float) for k, v in base["p"].items()}
    Q0 = {k: np.asarray(v, float) for k, v in (base.get("pole") or {}).items()}
    ph = rng.uniform(0, 2 * math.pi, 6)
    a = float(intensity)
    # periods (s): fast breathing of a man about to fight, a slow weight shift side to
    # side and front to back, a small knee bounce
    T_br, T_x, T_y, T_b = 1.6 + rng.uniform(-0.1, 0.1), 2.7, 3.6, 1.15
    keys = []
    for f in range(int(start), int(end) + 1):
        t = (f - start) / float(fps)
        br = math.sin(2 * math.pi * t / T_br + ph[0])
        sx = math.sin(2 * math.pi * t / T_x + ph[1]) + 0.3 * math.sin(2 * math.pi * t / 1.3 + ph[2])
        sy = math.sin(2 * math.pi * t / T_y + ph[3])
        bob = math.sin(2 * math.pi * t / T_b + ph[4])
        dh = a * np.array([0.022 * sx, 0.012 * sy, 0.007 * bob - 0.004 * abs(sx)])
        dc = dh * 0.8 + a * np.array([0, -0.004 * br, 0.006 * br])   # chest: breath lifts it
        dhead = dc * 1.05 + a * np.array([0.004 * math.sin(2 * math.pi * t / 2.1 + ph[5]), 0, 0])
        dhand = dc * 0.75 + a * np.array([0, 0.004 * br, 0.008 * math.sin(2 * math.pi * t / 1.9 + ph[2])])
        # the answer to the wind-up
        r = 0.0 if react_at is None else _smooth((f - react_at) / float(max(1, react_frames)))
        hips_r = np.zeros(3); chest_r = np.zeros(3); shield_r = np.zeros(3); sword_r = np.zeros(3)
        head_r = np.zeros(3)
        if r > 0:
            if react == "evade":
                hips_r = np.array([0.05, 0.08, -0.04]) * r
                chest_r = np.array([0.07, 0.11, -0.05]) * r
                shield_r = np.array([-0.02, 0.0, 0.03]) * r
                sword_r = np.array([0.0, 0.06, 0.02]) * r
            else:
                hips_r = np.array([0.0, 0.05, -0.035]) * r
                chest_r = np.array([0.0, 0.05, -0.05]) * r
                shield_r = np.array([-0.05, -0.12, 0.05]) * r    # forward and a little up, across the line (eyes over the rim)
                sword_r = np.array([0.0, 0.05, 0.03]) * r        # the sword arm draws back to answer
            head_r = chest_r + np.array([0, -0.01, -0.025]) * r    # chin down behind the shield
            breathe = 1.0 - 0.7 * r                                # he holds his breath
            dh *= breathe; dc *= breathe; dhead *= breathe; dhand *= breathe
        p = {}
        for k, v in P0.items():
            if k.startswith("foot"):
                p[k] = v
            elif k == "hips":
                p[k] = v + dh + hips_r
            elif k in ("chest", "shoulder_L", "shoulder_R"):
                p[k] = v + dc + chest_r
            elif k == "head":
                p[k] = v + dhead + head_r
            elif k == "hand_L":
                p[k] = v + dhand + chest_r + shield_r
            elif k == "hand_R":
                p[k] = v + dhand + chest_r + sword_r
            else:
                p[k] = v
        pole = {}
        for k, v in Q0.items():
            if k.startswith("leg"):
                pole[k] = v + dh * 0.5 + hips_r * 0.5
            else:
                pole[k] = v + dc + chest_r + (shield_r * 0.6 if k == "arm_L" else sword_r * 0.6)
        keys.append({"frame": f, "interp": "linear",
                     "label": "idle" if r <= 0 else ("react" if r < 1 else "braced"),
                     "p": {k: [round(float(x), 5) for x in v] for k, v in p.items()},
                     "pole": {k: [round(float(x), 5) for x in v] for k, v in pole.items()}})
    return {"keys": keys, "planted_drop": base["_drop"], "react_at": react_at, "react": react}


def idle_doc(pose, start=1, end=60, fps=30, root=(0, 0, 0), heading_deg=0.0,
             leg_length=0.9, name="combat_idle", live=None, **kw):
    """make_idle as a full anim doc in the world (both feet in contact all through).
    live (0.28, core/live.py): trunk and pelvis scale the idle's motion, arms the hands' drift."""
    from . import live as _live
    LV = _live.parse(live)
    kw["intensity"] = kw.get("intensity", 1.0) * 0.5 * (LV["trunk"] + LV["pelvis"])
    out = make_idle(pose, start, end, fps, leg_length=0.9, **kw)
    scale = leg_length / 0.9 if leg_length else 1.0
    d = aj.new_doc(fps=fps, frame_range=(start, end), leg_length=leg_length or 0.9, name=name)
    keys = []
    for k in out["keys"]:
        w = aj.pose_to_world(k, root, heading_deg, scale)
        keys.append({"frame": k["frame"], "interp": k["interp"], "label": k["label"], **w})
    if LV["arms"] != 1.0:
        from .gait import _live_hands
        _live_hands(keys, LV["arms"])
    d["keys"] = keys
    d["contacts"] = {"foot_L": [[start, end]], "foot_R": [[start, end]]}
    _live.stamp(d, LV)
    d["rig"]["hip_drop"] = 0.0              # 0.28: hips point level with the hip joints
    d["spine_rest"] = {"chest": [0.0, -0.012, 0.33], "head": [0.0, -0.062, 0.255], "lift": 1.0}   # gait.CHEST_OFF / HEAD_OFF
    d["note"] = (f"combat idle: breathing, weight shifts; feet planted (hips lowered "
                 f"{out['planted_drop'] * scale:.3f} m to reach)"
                 + (f"; answers the wind-up from frame {kw['react_at']} ({kw.get('react', 'shield')})"
                    if kw.get("react_at") is not None else ""))
    return d


def lead_in(strike_doc, pose, frames=30, fps=None, leg_length=None, blend=8, step_tol=0.12,
            step_frames=10, seed=3, keep_rear=False, **idle_kw):
    """0.30: the strike starts from the living combat stance, not from a frozen pose: `frames`
    of idle_doc(pose), then the strike, joined by stitch.stitch at the idle's last frame and
    the strike's first, with a real step where the feet differ more than step_tol. The
    strike's phases move with it, its props/rig/fps stay. Returns (doc, info), info as
    stitch.stitch's plus "shift" (frames the strike moved later).
    keep_rear (0.31): the strike's rear foot is put where the stance has it, so there is no
    join step (use it with a strike that steps on its wind-up, or the two steps overlap)."""
    from . import stitch as st
    b = aj.load(strike_doc)
    fps = fps or b.get("fps", 30)
    ll = leg_length or (b.get("rig") or {}).get("leg_length") or 0.9
    idl = idle_doc(pose, 1, int(frames), fps, (0, 0, 0), 0.0, leg_length=ll,
                   name="guard_idle", seed=seed, **idle_kw)
    if keep_rear:
        k0 = sorted(b["keys"], key=lambda k: k["frame"])[0]
        rear = "foot_R" if k0["p"]["foot_R"][1] > k0["p"]["foot_L"][1] else "foot_L"
        leg = "leg_" + rear[-1]
        lk = sorted(idl["keys"], key=lambda k: k["frame"])[-1]
        b = copy.deepcopy(b)
        for k in b["keys"]:
            if rear in k.get("p", {}):
                k["p"][rear] = list(lk["p"][rear])
            if leg in k.get("pole", {}) and leg in lk.get("pole", {}):
                k["pole"][leg] = list(lk["pole"][leg])
    d, info = st.stitch(idl, b, blend=int(blend), exit_frame=int(frames), entry_frame=int(aj.frame_range(b)[0]),
                        step_tol=step_tol, step_frames=int(step_frames))
    sh = int(info["b_shift_frames"])
    for k in ("props", "rig", "fps"):
        if k in b:
            d[k] = copy.deepcopy(b[k])
    if b.get("phases"):
        d["phases"] = {k: ([int(x) + sh for x in v] if isinstance(v, (list, tuple)) else int(v) + sh)
                       for k, v in b["phases"].items()}
    d["name"] = (b.get("name") or "strike") + "_from_stance"
    info = dict(info, shift=sh)
    return d, info
