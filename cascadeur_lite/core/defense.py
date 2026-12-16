"""0.34: defence, hit reactions by direction and moves in the line (no Blender needed).

Every clip starts and ends on the combat guard (stance.make_idle's first frame with the
same pose and seed), so it plays straight out of combat_idle and back into it; between the
two ends the guard keeps breathing and the move is laid on top as offsets of the hips,
chest, head and hands, with real steps of the feet.

Defence (kind, direction):
  block    the shield (left hand) goes to the threat: front, high, left, right. The blow
           lands at doc["events"][0]["frame"]: the shield is driven in, the body absorbs it
           in the knees and the trunk, holds, and goes back to guard.
  parry    the sword hand meets the blow: front (across the line), high (over the head),
           right (out to the sword side); the beat throws the blade outward, then guard.
  hit      a blow that gets through, from the front, back, left or right: the trunk and the
           head are thrown along the push (the head lags, a whip), the hands fly, one foot
           steps along the push to catch the weight, then steps back into the guard.
Line moves (formation):
  step     left, right (lead foot first, the other closes), back (the rear foot first,
           facing the enemy, shield up) and forward.
  turn     left or right on the spot, 90 degrees by default: the front foot steps round
           first, then the rear; the hips turn with the steps.
in_place=True removes the root motion like the walk transitions: doc["root"] holds, per
key, [x, y, yaw_deg] of the root in the world; doc["root_end"] is the last one.
Root space faces -Y, +X is the fighter's left, metres for a 0.9 m leg (scaled to the rig).
0.35: live= (core/live.py) lays weight, breath and follow-through over every move, and
variant=1, 2, ... gives a take with its own pace, delay and reach (see make and _vary).
"""
import copy
import math

import numpy as np

from . import animjson as aj
from . import stance
from .strikes import _rz, _quat

HEAD_OFF = np.array([0.0, -0.062, 0.255])     # head over the chest (gait.HEAD_OFF, spine_rest)
LOOK = np.array([0.0, -1.0, -0.12])
GUARD_KNUCKLE_L = np.array([-0.58, -0.70, 0.41])   # the shield fist's knuckles in the bundled guard           # the guard's look, ahead and a little down
REACH = 0.888                                 # hip joint to ankle (0.9 m leg): the knee keeps ~18 deg
HEAD_GAIN = 4.0                               # head lag (m) to a turn of the look
EFF = ("hips", "chest", "head", "hand_L", "hand_R")
PUSH = {"front": (0.0, 1.0, 0.0), "back": (0.0, -1.0, 0.0),
        "left": (-1.0, 0.0, 0.0), "right": (1.0, 0.0, 0.0)}   # the push of a blow FROM there
KINDS = {"block": ("front", "high", "left", "right"),
         "parry": ("front", "high", "right"),
         "hit": ("front", "back", "left", "right"),
         "step": ("left", "right", "back", "forward"),
         "turn": ("left", "right")}


def _v(*x):
    return np.array(x, float)


def _smooth(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def _herm(times, vals, t):
    """Piecewise cubic through (times, vals), Catmull-Rom tangents, at rest at both ends."""
    n = len(times)
    if t <= times[0]:
        return vals[0]
    if t >= times[-1]:
        return vals[-1]
    i = max(j for j in range(n - 1) if times[j] <= t)
    t0, t1 = times[i], times[i + 1]
    h = t1 - t0
    s = (t - t0) / h

    def tan(j):
        if j == 0 or j == n - 1:
            return vals[j] * 0.0
        return (vals[j + 1] - vals[j - 1]) / (times[j + 1] - times[j - 1])
    m0, m1 = tan(i) * h, tan(i + 1) * h
    return ((2 * s ** 3 - 3 * s ** 2 + 1) * vals[i] + (s ** 3 - 2 * s ** 2 + s) * m0
            + (-2 * s ** 3 + 3 * s ** 2) * vals[i + 1] + (s ** 3 - s ** 2) * m1)


def _jolt(x, T=0.2, tau=0.09):
    """A blow's shake: 0 at the hit, out along the push and back, dying away."""
    if x <= 0:
        return 0.0
    return math.exp(-x / tau) * math.sin(2 * math.pi * x / T) / 0.62


# ------------------------------------------------------------------ the moves
# pose: (time s, {effector: offset}); shake: {effector: vector} at the hit; steps:
# (foot, t0, t1, move); orient: (role, fwd, ref) blended in with the pose weight

def _block(direction):
    if direction == "front":
        pose = {"hand_L": _v(-0.06, -0.07, 0.02), "chest": _v(0, -0.02, -0.035),
                "hips": _v(0, 0.02, -0.035), "head": _v(0, -0.005, -0.055), "hand_R": _v(0, 0.06, 0.03)}
        shake = {"hand_L": _v(0, 0.07, -0.01), "chest": _v(0, 0.028, 0), "head": _v(0, 0.035, 0),
                 "hips": _v(0, 0.012, -0.012)}
    elif direction == "high":
        pose = {"hand_L": _v(-0.06, 0.20, 0.23), "chest": _v(0, 0.0, -0.045),
                "hips": _v(0, 0.01, -0.055), "head": _v(0, 0.01, -0.075), "hand_R": _v(0, 0.05, 0.0)}
        shake = {"hand_L": _v(0, 0.01, -0.08), "chest": _v(0, 0, -0.03), "head": _v(0, 0, -0.035),
                 "hips": _v(0, 0, -0.03)}
    elif direction == "left":
        pose = {"hand_L": _v(0.14, 0.12, -0.02), "chest": _v(0.02, 0.0, -0.03),
                "hips": _v(0.01, 0.02, -0.03), "head": _v(0.02, 0.0, -0.045), "hand_R": _v(0, 0.04, 0.02)}
        shake = {"hand_L": _v(-0.07, 0, 0), "chest": _v(-0.026, 0, 0), "head": _v(-0.03, 0, 0),
                 "hips": _v(-0.012, 0, -0.01)}
    else:   # right: the shield swings across the body
        pose = {"hand_L": _v(-0.29, 0.03, -0.05), "chest": _v(-0.03, -0.02, -0.03),
                "hips": _v(-0.01, 0.02, -0.03), "head": _v(-0.02, -0.01, -0.045), "hand_R": _v(-0.03, 0.10, 0.0)}
        shake = {"hand_L": _v(0.07, 0, 0), "chest": _v(0.026, 0, 0), "head": _v(0.03, 0, 0),
                 "hips": _v(0.012, 0, -0.01)}
    absorb = {k: v + (shake[k] * 0.25 if k in shake else 0) for k, v in pose.items()}
    times = [(0.0, {}), (0.12, {"hips": _v(0, 0, -0.008)}), (0.32, pose), (0.42, pose),
             (0.68, absorb), (1.08, {})]
    # the shield's face (the back of the left fist) turns to the threat; the knuckles stay
    # as near the guard's as they can
    face = _v(*{"front": (0.0, -1.0, 0.12), "high": (0.0, -0.35, 1.0),
                "left": (0.8, -0.58, 0.1), "right": (-0.72, -0.68, 0.1)}[direction])
    face = face / np.linalg.norm(face)
    kn = GUARD_KNUCKLE_L - (GUARD_KNUCKLE_L @ face) * face
    kn = kn / np.linalg.norm(kn)
    return {"poses": times, "hit": 0.42, "shake": shake, "end": 1.3, "steps": [],
            "event": "block", "orient": [("hand_L", "fist", [(0.32, kn)], (0.10, 0.80), face)]}


def _parry(direction):
    if direction == "front":
        meet = {"hand_R": _v(0.10, -0.18, 0.22), "chest": _v(-0.005, -0.02, -0.015),
                "hips": _v(0, 0.01, -0.02), "head": _v(0, 0, -0.02), "hand_L": _v(0, 0.03, -0.02)}
        beat = dict(meet, hand_R=_v(-0.06, -0.12, 0.20))
        shake = {"hand_R": _v(-0.06, 0.03, 0), "chest": _v(-0.01, 0.01, 0)}
        blade = (_v(0.35, -0.45, 0.82), _v(-0.25, -0.75, 0.6))
    elif direction == "high":
        meet = {"hand_R": _v(0.06, -0.22, 0.66), "chest": _v(0, 0.0, -0.035),
                "hips": _v(0, 0.01, -0.045), "head": _v(0, 0.01, -0.05), "hand_L": _v(0, 0.02, -0.02)}
        beat = dict(meet, hand_R=_v(0.0, -0.18, 0.62))
        shake = {"hand_R": _v(0, 0.01, -0.06), "chest": _v(0, 0, -0.02), "hips": _v(0, 0, -0.015)}
        blade = (_v(0.95, -0.25, 0.15), _v(0.9, 0.1, 0.3))
    else:   # right
        meet = {"hand_R": _v(-0.22, -0.20, 0.30), "chest": _v(-0.015, -0.01, -0.02),
                "hips": _v(-0.005, 0.01, -0.02), "head": _v(-0.01, 0, -0.025), "hand_L": _v(0, 0.02, 0)}
        beat = dict(meet, hand_R=_v(-0.30, -0.12, 0.26))
        shake = {"hand_R": _v(-0.05, 0.02, 0), "chest": _v(-0.012, 0, 0)}
        blade = (_v(-0.15, -0.35, 0.92), _v(-0.55, -0.1, 0.8))
    # the sword hand goes out and up in front of the body, not up past the shoulder (that
    # folds the elbow), and comes back down the same way
    via = {"front": _v(0.04, -0.14, 0.10), "high": _v(0.03, -0.28, 0.30),
           "right": _v(-0.12, -0.16, 0.14)}[direction]
    back = {"front": _v(0.0, -0.10, 0.08), "high": _v(0.0, -0.26, 0.30),
            "right": _v(-0.12, -0.12, 0.12)}[direction]
    lt = 0.05 if direction == "high" else 0.0     # over the head is a longer way up
    times = [(0.0, {}), (0.08, {"hips": _v(0, 0, -0.006)}), (0.17 + lt * 0.6, {"hand_R": via, "hips": _v(0, 0, -0.01)}),
             (0.26 + lt, meet), (0.34 + lt, meet), (0.50 + lt, beat), (0.70 + lt, dict(meet, hand_R=back)),
             (0.95 + lt, {})]
    return {"poses": times, "hit": 0.34 + lt, "shake": shake, "end": 1.15 + lt, "steps": [],
            "event": "parry", "orient": [("hand_R", "blade", [(0.26 + lt, blade[0]), (0.34 + lt, blade[0]),
                                                               (0.50 + lt, blade[1])], (0.10, 0.72 + lt), None)]}


def _hit(direction):
    d = _v(*PUSH[direction])
    z = _v(0, 0, 1)
    up = 0.03 if direction in ("front", "back") else 0.02
    times = [(0.0, {}), (0.10, {}),
             (0.22, {"hips": 0.04 * d - 0.03 * z, "chest": 0.09 * d - 0.04 * z, "head": 0.13 * d - 0.05 * z,
                     "hand_L": 0.06 * d + up * z, "hand_R": 0.07 * d + up * z}),
             (0.44, {"hips": 0.10 * d - 0.035 * z, "chest": 0.10 * d - 0.035 * z, "head": 0.11 * d - 0.04 * z,
                     "hand_L": 0.09 * d, "hand_R": 0.09 * d}),
             (0.70, {"hips": 0.10 * d - 0.02 * z, "chest": 0.08 * d - 0.02 * z, "head": 0.08 * d - 0.02 * z,
                     "hand_L": 0.08 * d, "hand_R": 0.08 * d}),
             (1.05, {})]
    foot = {"front": "R", "back": "L", "left": "R", "right": "L"}[direction]
    steps = [(foot, 0.24, 0.44, 0.22 * d), (foot, 0.72, 0.95, -0.22 * d)]
    return {"poses": times, "hit": 0.10, "shake": {"head": 0.03 * d}, "end": 1.3,
            "steps": steps, "event": "hit"}


def _step(direction, dist=0.32):
    d = {"left": _v(1, 0, 0), "right": _v(-1, 0, 0), "back": _v(0, 1, 0), "forward": _v(0, -1, 0)}[direction]
    first, second = {"left": ("L", "R"), "right": ("R", "L"), "back": ("R", "L"), "forward": ("L", "R")}[direction]
    D = dist * d
    body = lambda k, bob=0.0: {e: k * D + _v(0, 0, bob) for e in EFF}
    times = [(0.0, {}), (0.10, body(0.02, -0.006)), (0.36, body(0.5, -0.02)),
             (0.62, body(0.92, -0.012)), (0.80, body(1.0)), (0.95, body(1.0))]
    steps = [(first, 0.10, 0.38, D), (second, 0.34, 0.62, D)]
    return {"poses": times, "hit": None, "shake": {}, "end": 0.95, "steps": steps,
            "event": None, "root_move": D}


def _turn(direction, angle=90.0):
    yaw = float(angle) * (1.0 if direction == "left" else -1.0)
    return {"poses": [(0.0, {}), (0.95, {})], "hit": None, "shake": {}, "end": 0.95,
            "steps": [], "event": None, "turn": yaw}


# ------------------------------------------------------------------ build

def _vary(mv, kind, variant):
    """0.35: variant 1, 2, ... of a move for a line that should not move as one man: its own
    pace (time x0.9..1.1), a later or earlier answer (up to 60 ms), its own reach (blows:
    x0.88..1.12, each limb a little apart). Variant 0 is the tuned move. Steps keep their
    distance and turns their angle, so the line keeps its spacing."""
    if not variant:
        return mv, 1.0, 0.0
    rng = np.random.default_rng(7919 * int(variant) + 13)
    ts = float(rng.uniform(0.9, 1.1))
    delay = float(rng.uniform(0.0, 0.06 if mv["hit"] is not None else 0.04))
    if kind in ("block", "parry", "hit"):
        mv = copy.deepcopy(mv)
        amp = float(rng.uniform(0.88, 1.12))
        jit = {e: amp * float(rng.uniform(0.93, 1.07)) for e in EFF}
        mv["poses"] = [(t, {e: np.asarray(v, float) * jit[e] for e, v in p.items()})
                       for t, p in mv["poses"]]
        mv["shake"] = {e: np.asarray(v, float) * amp for e, v in mv["shake"].items()}
    return mv, ts, delay


def _bump(t, a, b, rise=0.12, fall=0.14):
    """0 before a, up to 1 over `rise`, down to 0 again over `fall` ending at b."""
    return _smooth((t - a) / rise) * (1.0 - _smooth((t - (b - fall)) / fall))


def _settle(x):
    """The body's answer to a weight it took: down first, a little back up past the guard,
    dying away (x s after the event)."""
    if x <= 0:
        return 0.0
    return -math.exp(-x / 0.32) * math.sin(2 * math.pi * x / 0.62)


def make(kind, direction, fps=30, pose=None, seed=0, in_place=True, leg_length=0.9,
         strength=1.0, dist=None, angle=90.0, name=None, live=None, variant=0):
    """One clip as an anim doc (world = root space, facing -Y), see the module note.
    pose: the guard (a library pose dict, default the bundled legionary "guard").
    strength scales the blow's shake and the reaction; dist (m) the step; angle the turn.
    0.35 live (core/live.py: a number or {"all","arms","trunk","pelvis","head"}; 0 = only
    the move, no breathing guard under it): pelvis = the weight (it goes onto the standing foot before a step, the body
    sinks into a landing and into a blow and settles back past the guard); trunk = the
    breath it costs (the chest heaves after a blow and the arms go with it) and the guard's
    own breathing; arms = the hands' follow-through (they lag and catch up with the body);
    head = the head's lag. variant 1, 2, ...: see _vary (each starts and ends on the same
    guard frame as variant 0)."""
    from . import live as _live
    from .secondary import _spring
    if kind not in KINDS or direction not in KINDS[kind]:
        raise ValueError(f"{kind!r} {direction!r}: one of {KINDS}")
    LV = _live.parse(live)
    if pose is None:
        import os
        lib = aj.load(os.path.join(os.path.dirname(os.path.dirname(__file__)), "examples",
                                   "poses_legionary.json"))
        pose = lib["poses"]["guard"]
    if kind == "block":
        mv = _block(direction)
    elif kind == "parry":
        mv = _parry(direction)
    elif kind == "hit":
        mv = _hit(direction)
    elif kind == "step":
        mv = _step(direction, dist if dist else 0.32)
    else:
        mv = _turn(direction, angle)
    mv, ts, delay = _vary(mv, kind, variant)
    st = float(strength)
    end = delay + mv["end"] * ts                      # real time
    F = int(round(end * fps)) + 1
    tmv = lambda t: max(0.0, (t - delay) / ts)        # real time -> the move's own time
    treal = lambda u: delay + u * ts
    # the guard under the move breathes as combat_idle(live=...) does (stance.idle_doc)
    inten = 0.5 * (LV["trunk"] + LV["pelvis"])
    idle = stance.make_idle(pose, 1, F, fps, seed=seed, leg_length=0.9, intensity=inten)["keys"]
    k0 = idle[0]
    B0 = {n: np.asarray(v, float) for n, v in k0["p"].items()}
    B0["head"] = B0["chest"] + HEAD_OFF
    tp = [t for t, _ in mv["poses"]]
    tracks = {e: [np.asarray(p.get(e, np.zeros(3)), float) * (st if kind == "hit" else 1.0)
                  for _, p in mv["poses"]] for e in EFF}
    blend_end = 0.3
    yaw_total = mv.get("turn", 0.0)
    feet0 = {s: B0["foot_" + s].copy() for s in "LR"}
    if yaw_total:
        mv["steps"] = [("L", 0.12, 0.44, None), ("R", 0.40, 0.74, None)]
    # ---- 0.35 liveliness: the weight, the breath (body space, before a turn)
    kp, kt, ka, kh = LV["pelvis"], LV["trunk"], LV["arms"], LV["head"]
    th = treal(mv["hit"]) if mv["hit"] is not None else None
    env = lambda t: _smooth(t / 0.12) * (1.0 - _smooth((t - (end - 0.32)) / 0.3))
    steps_r = [(s, treal(a), treal(b), m) for (s, a, b, m) in mv["steps"]]
    sink = {"block": 0.026, "parry": 0.016, "hit": 0.018}.get(kind, 0.0) * st

    def extra(t):
        """Offsets of hips, chest (and the hands and head, carried by the chest)."""
        h = np.zeros(3)
        c = np.zeros(3)
        if th is not None and kp > 0:
            h[2] += sink * kp * _settle(t - th)
            c[2] += 0.8 * sink * kp * _settle(t - th - 0.05)
        if kt > 0:
            if th is not None:
                x = t - th
                amp, T = 0.007, 0.85
            else:
                x = t - treal(0.15)
                amp, T = 0.004, 0.9
            if x > 0:
                rb = amp * kt * _smooth(x / 0.2) * math.exp(-x / 1.3) * math.sin(2 * math.pi * x / T)
                c = c + np.array([0.0, -0.4 * rb, rb])
        if kp > 0:
            for (s, a, b, _m) in steps_r:
                o = "R" if s == "L" else "L"
                if kind != "hit":
                    # the weight onto the standing foot before this one lifts
                    sh = feet0[o] - feet0[s]
                    sh[2] = 0.0
                    n = np.linalg.norm(sh)
                    if n > 1e-6:
                        sh = sh / n * 0.026 * kp
                        h = h + sh * _bump(t, a - 0.12, b - 0.02, 0.12, 0.16)
                        c = c + 0.6 * sh * _bump(t, a - 0.08, b + 0.02, 0.12, 0.16)
                # the foot lands: the body sinks into it and comes back
                w = (t - (b - 0.03)) / 0.24
                if 0.0 < w < 1.0:
                    d_ = 0.016 * kp * math.sin(math.pi * w)
                    h[2] -= d_
                    c[2] -= 0.7 * d_ * (1.0 if w > 0.12 else w / 0.12)
        e = env(t)
        return {"hips": h * e, "chest": c * e}

    def pre(i):
        t = i / float(fps)
        u = tmv(t)
        we = _smooth((t - (end - blend_end)) / blend_end)
        base = {n: (1 - we) * np.asarray(v, float) + we * np.asarray(k0["p"][n], float)
                for n, v in idle[i]["p"].items()}
        base["head"] = base["chest"] + HEAD_OFF
        bpole = {n: (1 - we) * np.asarray(v, float) + we * np.asarray(k0["pole"][n], float)
                 for n, v in idle[i]["pole"].items()}
        ex = extra(t)
        p = {}
        for e in EFF:
            off = _herm(tp, tracks[e], u)
            if mv["hit"] is not None and e in mv["shake"]:
                off = off + st * mv["shake"][e] * _jolt(u - mv["hit"])
            off = off + ex.get(e, ex["chest"] if e != "hips" else 0.0)
            p[e] = base[e] + off
        return t, u, base, bpole, p

    PRE = [pre(i) for i in range(F)]
    # follow-through: the hands and the head lag behind the trunk that carries them (a step,
    # the weight, a push) and catch up; their own move (the shield to the threat) stays sharp
    follow = {e: np.zeros((F, 3)) for e in ("hand_L", "hand_R", "head")}
    for e, k_, (fq, z_, lim) in (("hand_L", ka, (2.4, 0.5, 0.045)), ("hand_R", ka, (2.4, 0.5, 0.045)),
                                 ("head", kh, (2.6, 0.55, 0.03))):
        if k_ <= 0:
            continue
        tgt = np.array([pp[4]["chest"] for pp in PRE])   # what carries them, not their own move
        sim = _spring(tgt, fps, fq / max(0.3, k_) ** 0.5, z_, False)
        off = (sim - tgt) * min(1.5, k_)
        nrm = np.linalg.norm(off, axis=1, keepdims=True)
        off = np.where(nrm > lim, off * (lim / np.maximum(nrm, 1e-9)), off)
        follow[e] = off * np.array([[env(pp[0])] for pp in PRE])
    on = {s: [] for s in "LR"}
    keys, root = [], []
    hd = max((float(np.linalg.norm(tracks["head"][j] - tracks["chest"][j])) for j in range(len(tp))), default=0.0)
    head_on = (0.02, mv["end"] - 0.45) if (hd > 0.01 or "head" in mv["shake"] or kh > 0) else None
    for i in range(F):
        f = i + 1
        t, u, base, bpole, p = PRE[i]
        p0 = p
        p = {e: v + follow[e][i] if e in follow else v for e, v in p.items()}
        for s in "LR":
            # a lagging hand never reaches farther from the chest than the move puts it
            # (else the arm straightens and the elbow snaps)
            sh_ = p["chest"] + np.array([0.17 if s == "L" else -0.17, 0.0, 0.17])   # ~ the shoulder
            r0 = float(np.linalg.norm(p0["hand_" + s] - sh_))
            r1 = float(np.linalg.norm(p["hand_" + s] - sh_))
            if r1 > r0:
                p["hand_" + s] = sh_ + (p["hand_" + s] - sh_) * (r0 / r1)
        # turn: the body turns about the hips' vertical, the chest a beat ahead
        yaw = 0.0
        q = {}
        if yaw_total:
            s_ = _smooth((u - 0.10) / 0.68)
            yaw = yaw_total * s_
            lead = yaw_total * 0.08 * math.sin(math.pi * s_)
            Rh = _rz(yaw)
            for e in EFF:
                R = _rz(yaw + (lead if e in ("chest", "head", "hand_L", "hand_R") else 0.0))
                p[e] = R @ p[e] if e != "hips" else Rh @ p[e]
            q["hips"] = _quat(Rh)
        # the feet
        fyaws = {}
        for s in "LR":
            fp = feet0[s].copy()
            fyaw = 0.0
            lifted = False
            for (foot, t0, t1, mvec) in mv["steps"]:
                if foot != s:
                    continue
                uu = _smooth((u - t0) / (t1 - t0))
                if yaw_total:
                    tgt = _rz(yaw_total) @ feet0[s]
                    if u >= t0:
                        fp = feet0[s] + (tgt - feet0[s]) * uu
                        fyaw = yaw_total * uu
                else:
                    if u >= t0:
                        fp = fp + np.asarray(mvec) * uu
                if t0 < u < t1:
                    lifted = True
                    fp = fp + np.array([0, 0, 0.055 * math.sin(math.pi * (u - t0) / (t1 - t0))])
            p["foot_" + s] = fp
            fyaws[s] = fyaw
            if not lifted:
                on[s].append(f)
        # a leg never locks straight: past REACH from its hip joint to the ankle the whole
        # upper body sinks until it is back in reach (a step back, a push, a wide stance)
        drop = 0.0
        for s in "LR":
            hj = p["hips"] + _rz(yaw) @ np.array([0.11 if s == "L" else -0.11, 0.0, 0.0])
            v = hj - p["foot_" + s]
            hz2 = REACH ** 2 - v[0] ** 2 - v[1] ** 2
            if hz2 > 0 and v[2] > math.sqrt(hz2):
                drop = max(drop, v[2] - math.sqrt(hz2))
        if drop > 0:
            for e in EFF:
                p[e] = p[e] - np.array([0.0, 0.0, drop])
        # poles follow their limbs (see 0.34)
        pole = {}
        lead_ = (yaw_total * 0.08 * math.sin(math.pi * _smooth((u - 0.10) / 0.68))) if yaw_total else 0.0
        Rc = _rz(yaw + lead_) if yaw_total else np.eye(3)
        for n, v in bpole.items():
            s = n[-1]
            v = np.asarray(v, float)
            if n.startswith("leg"):
                hx = np.array([0.1 if s == "L" else -0.1, 0.0, 0.0])
                mid0 = (base["hips"] + hx + base["foot_" + s]) / 2
                mid1 = (p["hips"] + _rz(yaw) @ hx + p["foot_" + s]) / 2
                pole[n] = mid1 + _rz(fyaws[s]) @ (v - mid0)
            else:
                rel = (p["hand_" + s] - p["chest"]) - Rc @ (base["hand_" + s] - base["chest"])
                pole[n] = p["chest"] + Rc @ (v - base["chest"]) + 0.4 * rel
        look_w = Rc @ LOOK + HEAD_GAIN * ((p["head"] - p["chest"]) - Rc @ (base["head"] - base["chest"]))
        # in place: the root takes the travel and the turn
        rm = mv.get("root_move")
        rxy = (_smooth((u - 0.10) / 0.60) * rm) if rm is not None else np.zeros(3)
        rx = np.array([rxy[0], rxy[1], 0.0])
        if in_place and (rm is not None or yaw_total):
            Ri = _rz(-yaw)
            p = {k: Ri @ (x - rx) for k, x in p.items()}
            pole = {k: Ri @ (x - rx) for k, x in pole.items()}
            q = {k: _quat(Ri @ _qmat(v)) for k, v in q.items()}
        root.append([round(float(rx[0]), 4), round(float(rx[1]), 4), round(float(yaw), 3)])
        key = {"frame": f, "interp": "linear",
               "label": _label(mv, u) if t < end - 0.02 else "guard",
               "p": {k: [round(float(c), 5) for c in x] for k, x in p.items() if k != "head"},
               "pole": {k: [round(float(c), 5) for c in x] for k, x in pole.items()}}
        if q:
            key["q"] = {k: [round(float(c), 6) for c in v] for k, v in q.items()}
        orient = {}
        for role, ref, tab, (ta, tb), upv in mv.get("orient") or []:
            w = _smooth((u - ta) / 0.16) * (1.0 - _smooth((u - tb) / 0.3))
            if w > 0.001:
                tt = [x for x, _ in tab]
                fw = _herm(tt, [np.asarray(v, float) for _, v in tab], u) if len(tab) > 1 else np.asarray(tab[0][1], float)
                orient[role] = {"fwd": [round(float(c), 4) for c in fw / np.linalg.norm(fw)],
                                "ref": ref, "w": round(float(w), 3)}
                if upv is not None:
                    orient[role]["up"] = [round(float(c), 4) for c in upv]
        if head_on:
            w = _smooth((u - head_on[0]) / 0.12) * (1.0 - _smooth((u - head_on[1]) / 0.25))
            if w > 0.001:
                look = look_w if not (in_place and (rm is not None or yaw_total)) else _rz(-yaw) @ look_w
                orient["head"] = {"fwd": [round(float(c), 4) for c in look / np.linalg.norm(look)],
                                  "w": round(float(w), 3)}
        if orient:
            key["orient"] = orient
        keys.append(key)
    # scale to the rig and finish the doc as stance.idle_doc does
    scale = leg_length / 0.9 if leg_length else 1.0
    nm = name or f"{kind}_{direction}" + (f"_{int(round(abs(angle)))}" if kind == "turn" else "")
    if variant and not name:
        nm += f"_v{int(variant)}"
    d = aj.new_doc(fps=fps, frame_range=(1, F), leg_length=leg_length or 0.9, name=nm)
    out = []
    for k in keys:
        w = aj.pose_to_world(k, (0, 0, 0), 0.0, scale)
        k2 = {"frame": k["frame"], "interp": "linear", "label": k["label"], **w}
        for fld in ("q", "orient"):
            if fld in k:
                k2[fld] = k[fld]
        out.append(k2)
    d["keys"] = out
    if yaw_total:
        d["q_space"] = "rest"
    d["loop"] = False
    d["contacts"] = {"foot_" + s: _ranges(on[s]) for s in "LR"}
    d["rig"]["hip_drop"] = 0.0
    d["spine_rest"] = {"chest": [0.0, -0.012, 0.33], "head": [0.0, -0.062, 0.255], "lift": 1.0}
    if mv["hit"] is not None:
        d["events"] = [{"type": mv["event"], "frame": int(round(th * fps)) + 1,
                        "direction": direction}]
    if in_place and (mv.get("root_move") is not None or yaw_total):
        d["root"] = [[round(r[0] * scale, 4), round(r[1] * scale, 4), r[2]] for r in root]
        d["root_end"] = d["root"][-1]
    elif mv.get("root_move") is not None or yaw_total:
        r = root[-1]
        d["root_end"] = [round(r[0] * scale, 4), round(r[1] * scale, 4), r[2]]   # where it ends up
    _live.stamp(d, LV)
    if variant:
        d["variant"] = {"n": int(variant), "pace": round(ts, 3), "delay_s": round(delay, 3)}
    d["move"] = {"kind": kind, "direction": direction, "in_place": bool(in_place),
                 "starts_ends": "combat guard (combat_idle frame 1)"}
    what = {"block": "shield block", "parry": "sword parry", "hit": "hit reaction",
            "step": "step", "turn": f"turn {abs(angle):.0f} deg"}[kind]
    d["note"] = (f"{what} {direction}: from the combat guard and back to it, {F} frames"
                 + (f"; contact at frame {d['events'][0]['frame']}" if mv["hit"] is not None else "")
                 + ("; root motion in doc['root']" if d.get("root") else ""))
    return d


def chain(docs, name="combat_moves"):
    """Play several world-space moves (make(..., in_place=False)) one after another: each
    starts where the last one ended (doc["root_end"]: moved and turned), the shared guard
    frame is kept once. Returns one doc (frames from 1, contacts and events moved along)."""
    out = copy.deepcopy(docs[0])
    keys = [copy.deepcopy(k) for k in out["keys"]]
    cont = {e: [list(r) for r in rr] for e, rr in out["contacts"].items()}
    evs = [dict(e) for e in out.get("events") or []]
    o = np.zeros(3)
    yaw = 0.0
    re = docs[0].get("root_end")
    if re:
        o = o + _rz(yaw) @ np.array([re[0], re[1], 0.0])
        yaw += re[2]
    for d in docs[1:]:
        R = _rz(yaw)
        sh = len(keys) - 1
        for k in d["keys"][1:]:
            k = copy.deepcopy(k)
            k["frame"] = k["frame"] + sh
            for fld in ("p", "pole"):
                k[fld] = {n: [round(float(c), 5) for c in R @ np.asarray(v, float) + o]
                          for n, v in k[fld].items()}
            if k.get("q"):
                k["q"] = {n: [round(float(c), 6) for c in _quat(R @ _qmat(v))] for n, v in k["q"].items()}
            for ob in (k.get("orient") or {}).values():
                for fld in ("fwd", "up"):
                    if ob.get(fld):
                        ob[fld] = [round(float(c), 4) for c in R @ np.asarray(ob[fld], float)]
            keys.append(k)
        for e, rr in d["contacts"].items():
            for a, b in rr:
                a, b = a + sh, b + sh
                if cont.setdefault(e, []) and a <= cont[e][-1][1] + 1:
                    cont[e][-1][1] = max(cont[e][-1][1], b)
                else:
                    cont[e].append([a, b])
        for ev in d.get("events") or []:
            evs.append(dict(ev, frame=ev["frame"] + sh))
        re = d.get("root_end")
        if re:
            o = o + R @ np.array([re[0], re[1], 0.0])
            yaw += re[2]
    if any(k.get("q") for k in keys):
        out["q_space"] = "rest"
    out.update(keys=keys, contacts=cont, events=evs, frame_range=[1, len(keys)], name=name,
               root_end=[round(float(o[0]), 4), round(float(o[1]), 4), round(yaw, 3)])
    out.pop("root", None)
    out["move"] = {"chain": [d.get("name") for d in docs]}
    out["note"] = f"{len(docs)} moves chained, {len(keys)} frames"
    return out


def _qmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _ranges(frames):
    out = []
    for f in frames:
        if out and f == out[-1][1] + 1:
            out[-1][1] = f
        else:
            out.append([f, f])
    return out


def _label(mv, t):
    if mv["hit"] is not None and abs(t - mv["hit"]) < 0.02:
        return mv["event"]
    if t < 0.02:
        return "guard"
    if t > mv["end"] - 0.02:
        return "guard"
    return ""


def all_clips(fps=30, in_place=True, leg_length=0.9, variants=(0,), **kw):
    """Every kind and direction: {name: doc}; variants=(0, 1, 2) adds the _v1, _v2 takes of
    each (0.35) for a line that should not move as one man."""
    out = {}
    for k, drs in KINDS.items():
        for dr in drs:
            for v in variants:
                d = make(k, dr, fps=fps, in_place=in_place, leg_length=leg_length, variant=v, **kw)
                out[f"{k}_{dr}" + (f"_v{int(v)}" if v else "")] = d
    return out
