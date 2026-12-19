"""Cascadeur Lite 0.52 (3/6): Gaul with the long sword.

The long La Tene sword (props.gd "longsword", RightHand, point up) held high by the right shoulder,
point up; the long oval thureos (props.gd "thureos", shield_gaul.glb) gripped in the left fist at
the central boss, out in front. Their look against the Romans at 35 m: a wide, open stance with the
knees out, the sword standing up above the head, the board held well out from the body; big
overhead and forehand cuts instead of short thrusts; a loose, swaggering walk with the shoulders
rolling and a wild forward-leaning run.

Poses (cascadeur_lite/poses/gaul): gaul_guard (wide, point up), gaul_relaxed, gaul_march.
Clips (clips_glb/gaul):
  relaxed   relaxed_idle_a (weight from foot to foot, the sword point swinging), relaxed_idle_b
            (rolls the shoulders, looks along the line), relaxed_shout (sword brandished overhead);
  march     march_walk (sword on the shoulder, swagger), march_run;
  combat    guard (loop), run, cut_over (overhead cut down at the head), cut_fore (forehand cut
            from the right at the neck), shield_bash (the board punched out on the fist), impact,
            death.

Usage: build_gaul.py [clip ...]   (no args: all)
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import culture_kit as K  # noqa: E402
from culture_kit import B, G, X, Y, Z, gp, copy_loc, rotw, plant_feet, feet_of, track  # noqa: E402
from build_libyan import strike_body, N_STRIKE, K_HIT  # noqa: E402

CULT = "gaul"
W = "longsword"
S = "thureos"
ITEMS = [W, S]
BOARD = (W, S)
UP_D = gp._n(np.array([0.05, 1.0, 0.2]))           # the guard: point up, leaning a little forward
K.set_guard_items(CULT, ITEMS)

GUARD_SPEC = {"hips": (0, -0.06, 0), "trunk": (-6, 2, 0),
              "feet": {"L": (0.07, 0.04, 0), "R": (-0.07, -0.04, 0)},
              "right": {"item": W, "wrist": (-0.32, 1.26, 0.18), "dir": UP_D, "pole": (-0.42, 0.98, 0.0)},
              "left": {"kind": "fist", "item": S, "wrist": (0.30, 1.00, 0.42), "face": (0.1, 0, 1), "up": (0, 1, 0),
                       "pole": (0.44, 0.95, 0.2)},
              "look": (0, 1.55, 3.0)}
# relaxed: the sword hanging point down by the right leg, the board stood at his left side
RELAXED_SPEC = {"base": "relaxed",
                "right": {"item": W, "wrist": (-0.27, 0.95, 0.10), "dir": gp._n(np.array([-0.1, -1.0, 0.4]))},
                "left": {"kind": "fist", "item": S, "wrist": (0.30, 0.80, 0.10), "face": (1, 0, 0.15),
                         "up": (0, 0.95, 0.3)}}
# march: the sword on the right shoulder, point up and back; the board carried at the side
MARCH_SPEC = {"base": "relaxed",
              "right": {"item": W, "wrist": (-0.26, 1.20, 0.22), "dir": gp._n(np.array([0.05, 0.85, -0.5])),
                        "pole": (-0.32, 0.98, 0.0)},
              "left": {"kind": "fist", "item": S, "wrist": (0.30, 0.80, 0.10), "face": (1, 0, 0.15),
                       "up": (0, 0.95, 0.3)}}


def make_poses():
    out = {}
    for name, spec in (("gaul_guard", GUARD_SPEC), ("gaul_relaxed", RELAXED_SPEC), ("gaul_march", MARCH_SPEC)):
        L, rep = K.pose(spec)
        K.save_pose(L, CULT, name, label=name.replace("_", " "))
        out[name] = L
        print(name, {s: {k: v for k, v in r.items() if k in ("wrist_error_mm", "face_error_deg", "over_deg", "roll")}
                     for s, r in rep.items()}, "sword", [np.round(e, 3) for e in K.ends(G(L), W)], flush=True)
    return out


def P(name):
    return K.load_pose(CULT, name)


def fist(wrist, face=(0.1, 0, 1), up=(0, 1, 0)):
    return {"kind": "fist", "item": S, "wrist": wrist, "face": gp._n(np.array(face, float)), "up": up, "pole": None}


# --------------------------------------------------------------------------- relaxed
def relaxed_idle(var):
    base = P("gaul_relaxed")
    ft = feet_of(base)
    n = 110 if var == "a" else 120
    out = []
    for k in range(n + 1):
        u = k / n
        L = copy_loc(base)
        if var == "a":                      # shifts his weight from foot to foot, restless
            s = math.sin(2 * math.pi * u)
            L[K.HI][0] = K.hips_pos(L) + np.array([0.03 * s, -0.006 * abs(s), 0.0])
            rotw(L, "Hips", Z, -2.5 * s)
            rotw(L, "Spine", Z, 2.0 * s)
            rotw(L, "Spine1", Y, 3.0 * s)
            rotw(L, "RightArm", Y, 6.0 * math.sin(2 * math.pi * 2 * u))   # the hanging blade swings
            br = math.sin(2 * math.pi * 3 * u) ** 2
            rotw(L, "Spine1", X, -0.8 * br)
            rotw(L, "Neck", Y, -6.0 * s)
        else:                               # rolls the shoulders, looks right then left along the line
            look = 26.0 * math.sin(2 * math.pi * u) * math.sin(math.pi * u)
            rotw(L, "Neck", Y, -0.4 * look)
            rotw(L, "Head_d", Y, -0.6 * look)
            sh = math.sin(math.pi * min(1.0, u / 0.3)) ** 2
            rotw(L, "LeftShoulder", Z, -5.0 * sh)
            rotw(L, "RightShoulder", Z, 5.0 * sh)
            rotw(L, "Spine2", X, -2.0 * sh)
            br = math.sin(2 * math.pi * 3 * u) ** 2
            rotw(L, "Spine1", X, -0.8 * br)
        plant_feet(L, ft)
        out.append(L)
    out[-1] = copy_loc(out[0])
    label = {"a": "shifts his weight, the sword swinging", "b": "rolls the shoulders, looks along the line"}[var]
    return K.write(CULT, f"relaxed_idle_{var}", out, "loop", label, ITEMS, base="gaul_relaxed",
                   extra={"state": "relaxed (1)"})


def relaxed_shout():
    """The war cry: the sword thrown up overhead, shaken twice, the head back, then down."""
    base = P("gaul_relaxed")
    ft = feet_of(base)
    n = 60
    gb = G(base)
    w0 = gb[B.names["RightHand_d"]][:3, 3]

    def body(k):
        e = K.R.env(k / n, 0.22, 0.8)
        L = copy_loc(base)
        L[K.HI][0] = K.hips_pos(L) + np.array([0.0, -0.015 * e, 0.0])
        rotw(L, "Spine1", X, -6.0 * e)
        rotw(L, "Spine2", X, -5.0 * e)
        rotw(L, "Neck", X, -16.0 * e)
        plant_feet(L, ft)
        return L

    def hi(dy, dz, lean):
        return lambda L: {"item": W, "wrist": w0 + np.array([0.12, dy, dz]),
                          "dir": gp._n(np.array([lean, 1.0, 0.25])),
                          "pole": w0 + np.array([-0.06, dy - 0.28, dz + 0.02])}
    def fwd(dy):
        return lambda L: {"item": W, "wrist": w0 + np.array([0.10, dy, 0.22]), "dir": gp._n(np.array([0.0, 0.15, 1.0])),
                          "pole": w0 + np.array([-0.10, dy - 0.25, 0.0])}
    keys = {"R": [(0, None), (6, fwd(0.12)), (13, hi(0.42, 0.10, 0.0)), (20, hi(0.48, 0.12, -0.05)), (27, hi(0.46, 0.12, 0.08)),
                  (34, hi(0.48, 0.12, -0.05)), (42, hi(0.44, 0.11, 0.05)), (49, hi(0.22, 0.08, 0.0)), (55, fwd(0.10)), (n, None)]}
    fr, rep = K.keyed_frames(n, body, keys, base)
    return K.write(CULT, "relaxed_shout", fr, "once", "war cry: sword brandished overhead", ITEMS, base="gaul_relaxed",
                   extra={"state": "relaxed (1)"}, events={"shout": 20})


# --------------------------------------------------------------------------- march
def march(kind):
    carry = P("gaul_march")
    if kind == "walk":     # loose swagger: long rolling steps, the shoulders and hips swinging
        fr, move = K.gait("walk", carry, stride=1.0, lift=1.0, period=32, hips_dy=-0.012, bounce=0.012, sway=0.022,
                          lean=-1.0, twist=6.0, swing=(1.0, 4.0), head=-3.0)
    else:
        fr, move = K.gait("run", carry, stride=1.0, lift=1.0, period=20, hips_dy=-0.02, bounce=0.014, sway=0.014,
                          lean=6.0, twist=4.0, swing=(1.5, 2.0), head=4.0)
    return K.write(CULT, f"march_{kind}", fr, "loop", f"march {kind}, sword on the shoulder", ITEMS,
                   move=round(move, 3), extra={"state": "march (2)", "carry_pose": "gaul_march"})


# --------------------------------------------------------------------------- combat
def guard():
    base = P("gaul_guard")
    fr = K.breath(base, n=60, bob=0.010, pitch=1.2, sway=0.010, head=3.0, arms=1.0)
    return K.write(CULT, "guard", fr, "loop", "guard, wide, sword point up", ITEMS, base="gaul_guard",
                   extra={"state": "combat (3)"})


def run():
    base = P("gaul_guard")
    fr, move = K.gait("run", base, stride=1.0, lift=1.0, period=20, hips_dy=-0.02, bounce=0.014, sway=0.012,
                      lean=6.0, twist=2.0, swing=(1.0, 0.5), head=8.0,
                      arm_fn=lambda L, z, u: (rotw(L, "LeftArm", Y, -20.0), rotw(L, "LeftArm", X, -8.0)))   # 0.53: board up off the thigh
    return K.write(CULT, "run", fr, "loop", "charge, sword up, board out", ITEMS, move=round(move, 3),
                   extra={"state": "combat (3)", "carry_pose": "gaul_guard"}, board=BOARD)


def _board(a0, hips0, dz, dy=0.0, face=(0.1, 0, 1)):
    return lambda L: fist(a0 + (G(L)[K.HI][:3, 3] - hips0) * np.array([1, 0, 1]) + np.array([0.0, dy, dz]), face)


def cut(var):
    base = P("gaul_guard")
    gb = G(base)
    a0 = gb[B.names["LeftHand_d"]][:3, 3]
    hips0 = gb[K.HI][:3, 3]
    if var == "over":      # raised over the head and brought straight down at the head
        tgt = np.array([-0.22, 1.30, 1.95])
        body = strike_body(base, step=0.18, lunge=0.05, yaw=6.0, pitch=10.0, wind_yaw=-4.0)

        def wind(L):
            w = K.offset(L, base, "R", (0.04, 0.24, -0.14))
            return {"item": W, "wrist": w, "dir": gp._n(np.array([0.05, 0.55, -1.0])),
                    "pole": w + np.array([-0.24, -0.10, -0.10])}

        def top(L):
            w = K.offset(L, base, "R", (0.02, 0.26, 0.10))
            return {"item": W, "wrist": w, "dir": gp._n(np.array([0.05, 1.0, 0.35])),
                    "pole": w + np.array([-0.26, -0.16, -0.06])}

        def hit(dy, dz):
            def f(L):
                w = K.offset(L, base, "R", (0.02, dy, dz))
                return {"item": W, "wrist": w, "dir": gp._n(tgt - w), "pole": w + np.array([-0.28, -0.12, -0.12])}
            return f
        keys_r = [(0, None), (6, wind), (11, top), (K_HIT, hit(0.02, 0.40)), (K_HIT + 3, hit(-0.04, 0.38)),
                  (N_STRIKE, None)]
        label = "overhead cut down at the head"
    else:                  # forehand: drawn back over the right shoulder, swung across at the neck
        tgt = np.array([-0.08, 1.42, 1.95])
        body = strike_body(base, step=0.18, lunge=0.05, yaw=14.0, pitch=4.0, wind_yaw=-4.0)

        def wind(L):
            w = K.offset(L, base, "R", (0.0, 0.16, -0.12))
            return {"item": W, "wrist": w, "dir": gp._n(np.array([-0.05, 0.7, -0.7])),
                    "pole": w + np.array([-0.15, -0.26, -0.05])}

        def mid(L):
            w = K.offset(L, base, "R", (-0.08, 0.12, 0.12))
            return {"item": W, "wrist": w, "dir": gp._n(np.array([-0.3, 0.5, 0.8])),
                    "pole": w + np.array([-0.20, -0.25, -0.05])}

        def hit(dx, dy, dz):
            def f(L):
                w = K.offset(L, base, "R", (dx, dy, dz))
                return {"item": W, "wrist": w, "dir": gp._n(tgt - w), "pole": w + np.array([-0.26, -0.18, -0.10])}
            return f
        keys_r = [(0, None), (6, wind), (11, mid), (K_HIT, hit(0.02, 0.0, 0.38)), (K_HIT + 3, hit(0.04, -0.04, 0.36)),
                  (N_STRIKE, None)]
        label = "forehand cut from the right at the neck"
    keys = {"R": keys_r,
            "L": [(0, None), (K_HIT, _board(a0, hips0, 0.04)), (N_STRIKE - 6, _board(a0, hips0, 0.0)),
                  (N_STRIKE, None)]}
    fr, rep = K.keyed_frames(N_STRIKE, body, keys, base, dense=W)
    tip = K.ends(G(fr[K_HIT]), W)[1]
    print("cut", var, "tip at contact", np.round(tip, 3), "aim", tgt, flush=True)
    return K.write(CULT, f"cut_{var}", fr, "strike", label, ITEMS, base="gaul_guard", board=BOARD,
                   release=round(K_HIT / N_STRIKE, 4), events={"contact": K_HIT},
                   extra={"state": "combat (3)", "aim_m": [round(float(x), 3) for x in tip]})


def shield_bash():
    """The board punched out on the straight left arm, a step in behind it, the sword held up and
    back, then back to the guard."""
    base = P("gaul_guard")
    gb = G(base)
    a0 = gb[B.names["LeftHand_d"]][:3, 3]
    hips0 = gb[K.HI][:3, 3]
    body = strike_body(base, step=0.20, lunge=0.05, yaw=-10.0, pitch=6.0, wind_yaw=6.0)

    def sword(L):
        return {"item": W, "wrist": K.offset(L, base, "R", (-0.02, 0.04, -0.08)), "dir": UP_D,
                "pole": K.offset(L, base, "R", (-0.12, -0.28, -0.20))}
    keys = {"L": [(0, None), (7, _board(a0, hips0, -0.06)), (K_HIT, _board(a0, hips0, 0.18, 0.02, (0.05, 0.05, 1))),
                  (K_HIT + 4, _board(a0, hips0, 0.16, 0.02, (0.05, 0.05, 1))), (24, _board(a0, hips0, 0.02)),
                  (N_STRIKE, None)],
            "R": [(0, None), (K_HIT, sword), (N_STRIKE, None)]}
    fr, rep = K.keyed_frames(N_STRIKE, body, keys, base, dense=W)
    return K.write(CULT, "shield_bash", fr, "strike", "board punched out on the fist", ITEMS,
                   base="gaul_guard", board=BOARD, release=round(K_HIT / N_STRIKE, 4), events={"contact": K_HIT},
                   extra={"state": "combat (3)"})


def impact():
    """Struck on the board: it is knocked back toward him, a half step back on the right foot, the
    sword point jolts out, then he settles back into the guard."""
    base = P("gaul_guard")
    gb = G(base)
    a0 = gb[B.names["LeftHand_d"]][:3, 3]
    hips0 = gb[K.HI][:3, 3]
    ft = feet_of(base)
    n = 30
    fR1 = K.moved(ft["R"], (0.0, 0.0, -0.12))
    hz = [(0, 0.0), (5, -0.07), (10, -0.09), (22, -0.02), (n, 0.0)]
    yw = [(0, 0.0), (5, 8.0), (12, 4.0), (n, 0.0)]
    pt = [(0, 0.0), (4, -5.0), (12, -2.0), (n, 0.0)]

    def body(k):
        L = copy_loc(base)
        L[K.HI][0] = K.hips_pos(L) + np.array([0.0, float(track([(0, 0.0), (6, 0.01), (14, -0.01), (n, 0.0)], k)),
                                               float(track(hz, k))])
        K.turn_trunk(L, float(track(yw, k)), float(track(pt, k)))
        rotw(L, "Neck", X, float(track([(0, 0.0), (4, -12.0), (12, -4.0), (n, 0.0)], k)))
        if k < 2:
            fr_ = ft["R"]
        elif k < 9:
            fr_ = K.step_foot(ft["R"], fR1, (k - 2) / 7.0, lift=0.04)
        elif k < 18:
            fr_ = fR1
        elif k < 27:
            fr_ = K.step_foot(fR1, ft["R"], (k - 18) / 9.0, lift=0.04)
        else:
            fr_ = ft["R"]
        plant_feet(L, {"L": ft["L"], "R": fr_})
        return L

    def sword(dx, dy, dz, d):
        return lambda L: {"item": W, "wrist": K.offset(L, base, "R", (dx, dy, dz)), "dir": gp._n(np.array(d, float)),
                          "pole": K.offset(L, base, "R", (dx - 0.10, dy - 0.28, dz - 0.18))}
    keys = {"L": [(0, None), (4, _board(a0, hips0, -0.10, -0.03, (0.15, 0.15, 1))),
                  (12, _board(a0, hips0, -0.04, -0.01, (0.12, 0.05, 1))), (n, None)],
            "R": [(0, None), (5, sword(-0.06, -0.02, -0.04, (-0.25, 0.9, 0.3))), (14, sword(0.0, 0.0, 0.0, UP_D)),
                  (n, None)]}
    fr, rep = K.keyed_frames(n, body, keys, base)
    return K.write(CULT, "impact", fr, "once", "struck on the board", ITEMS, base="gaul_guard", board=BOARD,
                   extra={"state": "combat (3)"}, events={"hit": 2})


def death():
    """Run through: he folds over the belly and pitches forward onto his face (death_b); the sword
    goes down with the arm, the board falls away on the fist."""
    base = P("gaul_guard")
    gb = G(base)
    a0 = gb[B.names["LeftHand_d"]][:3, 3]
    hips0 = gb[K.HI][:3, 3]

    def board(dy, dz):
        return lambda L: fist(a0 + (G(L)[K.HI][:3, 3] - hips0) + np.array([0.02, dy, dz]), (0.2, -0.3, 1))
    keys = {"R": [(0, None), (22, None)],
            "L": [(0, None), (10, board(0.0, 0.02)), (22, board(0.02, 0.04))]}
    return K.death(CULT, "gaul_guard", ITEMS, keys, shield=S, spec="death_b",
                   label="Death: run through, pitches forward onto his face")


ALL = {"poses": make_poses, "relaxed_idle_a": lambda: relaxed_idle("a"), "relaxed_idle_b": lambda: relaxed_idle("b"),
       "relaxed_shout": relaxed_shout, "march_walk": lambda: march("walk"), "march_run": lambda: march("run"),
       "guard": guard, "run": run, "cut_over": lambda: cut("over"), "cut_fore": lambda: cut("fore"),
       "shield_bash": shield_bash, "impact": impact, "death": death}

if __name__ == "__main__":
    names = sys.argv[1:] or list(ALL)
    res = {}
    for nm in names:
        r = ALL[nm]()
        if isinstance(r, dict) and "ok" in r:
            res[nm] = "OK" if r["ok"] else "FAIL: " + "; ".join(r["fails"])
    for k, v in res.items():
        print(f"{k:16s} {v}", flush=True)
