"""Cascadeur Lite 0.52 (2/6): Greek hoplite.

The doru (props.gd "spear", prop_04, RightHand) held overarm above the shoulder, point down at the
face over the shields, or dropped underarm for a low thrust; the hoplon on the left forearm through
the porpax (the same forearm mount and model as the Libyan aspis: item "aspis", prop_08, LeftForeArm).
Their look against the Romans and the Libyans at 35 m: tall and upright, turned side-on behind the
big round board, the spear arm high with the elbow out, the shaft sloping down over the rim; a
measured, even, upright march with the spear sloped back over the shoulder.

Poses (cascadeur_lite/poses/hoplite): hoplite_guard (overarm), hoplite_relaxed, hoplite_march.
Clips (clips_glb/hoplite):
  relaxed   relaxed_idle_a (leans on the spear), relaxed_idle_b (rolls the shoulders, looks along
            the line), relaxed_shout (the paean: spear raised overhead and held);
  march     march_walk (spear sloped back over the shoulder), march_run;
  combat    guard (loop, overarm), run, thrust_over (overarm, down at the face over the rim),
            thrust_under (the arm dropped, an underarm thrust at the belly, back up to the guard),
            shield_push (othismos: shoulder in the board, a heave forward), impact, death.

Usage: build_hoplite.py [clip ...]   (no args: all)
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import culture_kit as K  # noqa: E402
from culture_kit import B, G, X, Y, Z, gp, copy_loc, rotw, plant_feet, feet_of, track  # noqa: E402
from build_libyan import strike_body, N_STRIKE, K_HIT  # noqa: E402

CULT = "hoplite"
ITEMS = ["spear", "aspis"]
BOARD = ("spear", "aspis")
OVER_D = gp._n(np.array([0.02, -0.20, 1.0]))        # overarm: the point sloping down to the front
K.set_guard_items(CULT, ITEMS)

GUARD_SPEC = {"hips": (0, -0.03, 0), "trunk": (-20, 3, 0),
              "right": {"item": "spear", "wrist": (-0.24, 1.50, 0.18), "dir": OVER_D, "pole": (-0.45, 1.25, -0.05)},
              "left": {"kind": "aspis", "wrist": (0.06, 1.14, 0.36), "face": (0.2, 0, 1), "up": (0, 1, 0),
                       "pole": (0.30, 1.12, 0.22)},
              "look": (0, 1.55, 3.0)}
# relaxed: upright, the spear grounded by the right foot, the board hanging on the arm at his side
RELAXED_SPEC = {"base": "relaxed",
                "right": {"item": "spear", "wrist": (-0.27, 0.90, 0.16), "dir": gp._n(np.array([-0.02, 1.0, 0.03]))},
                "left": {"kind": "aspis", "wrist": (0.30, 0.98, 0.28), "face": (1, -0.15, 0), "up": (0, 0.3, 1),
                         "pole": (0.26, 1.13, 0.04)}}
# march: the spear sloped back over the right shoulder, point up and behind
MARCH_SPEC = {"base": "relaxed",
              "right": {"item": "spear", "wrist": (-0.27, 1.22, 0.22), "dir": gp._n(np.array([0.05, 0.92, -0.38])),
                        "pole": (-0.32, 1.0, 0.0)},
              "left": {"kind": "aspis", "wrist": (0.30, 1.00, 0.30), "face": (1, -0.15, 0), "up": (0, 0.3, 1),
                       "pole": (0.26, 1.14, 0.04)}}


def make_poses():
    out = {}
    for name, spec in (("hoplite_guard", GUARD_SPEC), ("hoplite_relaxed", RELAXED_SPEC), ("hoplite_march", MARCH_SPEC)):
        L, rep = K.pose(spec)
        K.save_pose(L, CULT, name, label=name.replace("_", " "))
        out[name] = L
        print(name, {s: {k: v for k, v in r.items() if k in ("wrist_error_mm", "face_error_deg", "over_deg", "roll")}
                     for s, r in rep.items()}, "spear", [np.round(e, 3) for e in K.ends(G(L), "spear")], flush=True)
    return out


def P(name):
    return K.load_pose(CULT, name)


# --------------------------------------------------------------------------- relaxed
def relaxed_idle(var):
    base = P("hoplite_relaxed")
    ft = feet_of(base)
    n = 100 if var == "a" else 120
    out = []
    for k in range(n + 1):
        u = k / n
        L = copy_loc(base)
        if var == "a":                      # leans onto the spear and straightens again
            e = math.sin(math.pi * u) ** 2
            L[K.HI][0] = K.hips_pos(L) + np.array([-0.035 * e, -0.008 * e, 0.0])
            rotw(L, "Hips", Z, 2.5 * e)
            rotw(L, "Spine", Z, -3.0 * e)
            rotw(L, "Spine1", Z, -1.5 * e)
            br = math.sin(2 * math.pi * 2 * u) ** 2
            rotw(L, "Spine1", X, -0.8 * br)
            rotw(L, "Neck", Z, 3.0 * e)
        else:                               # rolls the shoulders, looks right then left along the line
            look = 24.0 * math.sin(2 * math.pi * u) * math.sin(math.pi * u)
            rotw(L, "Neck", Y, -0.4 * look)
            rotw(L, "Head_d", Y, -0.6 * look)
            sh = math.sin(math.pi * min(1.0, u / 0.3)) ** 2
            rotw(L, "LeftShoulder", Z, -4.0 * sh)
            rotw(L, "RightShoulder", Z, 4.0 * sh)
            br = math.sin(2 * math.pi * 3 * u) ** 2
            rotw(L, "Spine1", X, -0.8 * br)
        plant_feet(L, ft)
        out.append(L)
    out[-1] = copy_loc(out[0])
    label = {"a": "leans on the spear", "b": "rolls the shoulders, looks along the line"}[var]
    return K.write(CULT, f"relaxed_idle_{var}", out, "loop", label, ITEMS, base="hoplite_relaxed",
                   extra={"state": "relaxed (1)"})


def relaxed_shout():
    """The paean: the spear lifted overhead in one long push and held, the head back, then down."""
    base = P("hoplite_relaxed")
    ft = feet_of(base)
    n = 54
    gb = G(base)
    w0 = gb[B.names["RightHand_d"]][:3, 3]
    up = gp._n(np.array([0.03, 1.0, 0.10]))

    def body(k):
        e = K.R.env(k / n, 0.25, 0.78)
        L = copy_loc(base)
        L[K.HI][0] = K.hips_pos(L) + np.array([0.0, -0.01 * e, 0.0])
        rotw(L, "Spine1", X, -5.0 * e)
        rotw(L, "Spine2", X, -4.0 * e)
        rotw(L, "Neck", X, -14.0 * e)
        plant_feet(L, ft)
        return L

    def hi(dy, dz):
        return lambda L: {"item": "spear", "wrist": w0 + np.array([0.06, dy, dz]), "dir": up,
                          "pole": w0 + np.array([0.02, dy - 0.28, dz + 0.12])}
    keys = {"R": [(0, None), (14, hi(0.38, 0.12)), (22, hi(0.46, 0.13)), (36, hi(0.44, 0.13)), (44, hi(0.20, 0.08)),
                  (n, None)]}
    fr, rep = K.keyed_frames(n, body, keys, base)
    return K.write(CULT, "relaxed_shout", fr, "once", "paean: spear raised overhead", ITEMS, base="hoplite_relaxed",
                   extra={"state": "relaxed (1)"}, events={"shout": 22})


# --------------------------------------------------------------------------- march
def march(kind):
    carry = P("hoplite_march")
    if kind == "walk":     # measured and upright: long even steps, almost no bounce or lean
        fr, move = K.gait("walk", carry, stride=1.02, lift=0.8, period=36, hips_dy=-0.005, bounce=0.004, sway=0.008,
                          lean=0.5, twist=2.0, swing=(1.0, 2.0), head=-2.0)
    else:
        fr, move = K.gait("run", carry, stride=0.95, lift=0.8, period=22, hips_dy=-0.015, bounce=0.008, sway=0.008,
                          lean=2.5, twist=0.5, swing=(1.5, 3.0))
    return K.write(CULT, f"march_{kind}", fr, "loop", f"march {kind}, spear sloped on the shoulder", ITEMS,
                   move=round(move, 3), extra={"state": "march (2)", "carry_pose": "hoplite_march"})


# --------------------------------------------------------------------------- combat
def guard():
    base = P("hoplite_guard")
    fr = K.breath(base, n=60, bob=0.008, pitch=1.0, sway=0.006, head=2.0, arms=0.8)
    return K.write(CULT, "guard", fr, "loop", "guard, spear overarm", ITEMS, base="hoplite_guard",
                   extra={"state": "combat (3)"})


def run():
    base = P("hoplite_guard")
    fr, move = K.gait("run", base, stride=0.9, lift=0.85, period=22, hips_dy=-0.01, bounce=0.01, sway=0.006,
                      lean=2.0, twist=1.0, swing=(1.5, 1.0), head=6.0)
    return K.write(CULT, "run", fr, "loop", "run, spear overarm, board up", ITEMS, move=round(move, 3),
                   extra={"state": "combat (3)", "carry_pose": "hoplite_guard"}, board=BOARD)


def _aspis(a0, hips0, dz, dy=0.0, face=(0.2, 0, 1)):
    return lambda L: {"wrist": a0 + (G(L)[K.HI][:3, 3] - hips0) * np.array([1, 0, 1]) + np.array([0.0, dy, dz]),
                      "face": gp._n(np.array(face, float)), "up": (0, 1, 0), "pole": None}


def thrust(var):
    base = P("hoplite_guard")
    gb = G(base)
    a0 = gb[B.names["LeftHand_d"]][:3, 3]
    hips0 = gb[K.HI][:3, 3]
    if var == "over":      # overarm, stabbed down at the face over the rims
        tgt = np.array([-0.42, 1.56, 2.40])
        body = strike_body(base, step=0.22, lunge=0.08, yaw=10.0, pitch=4.0)

        def back(L):
            return {"item": "spear", "wrist": K.offset(L, base, "R", (0.02, 0.05, -0.18)), "dir": OVER_D,
                    "pole": K.offset(L, base, "R", (-0.20, -0.22, -0.30))}

        def mid(L):
            w = K.offset(L, base, "R", (-0.05, 0.0, 0.10))
            return {"item": "spear", "wrist": w, "dir": gp._n(0.5 * OVER_D + 0.5 * gp._n(tgt - w)),
                    "pole": w + np.array([-0.21, -0.21, -0.28])}

        def hit(L):
            w = K.offset(L, base, "R", (-0.09, -0.02, 0.38))
            return {"item": "spear", "wrist": w, "dir": gp._n(tgt - w), "pole": w + np.array([-0.22, -0.20, -0.25])}
        keys_r = [(0, None), (6, back), (11, mid), (K_HIT, hit), (K_HIT + 3, hit), (N_STRIKE, None)]
        label = "overarm thrust down at the face, over the rim"
    else:                  # the arm dropped to the hip, an underarm thrust at the belly, back up
        tgt = np.array([-0.30, 1.12, 2.30])
        body = strike_body(base, step=0.22, lunge=0.07, yaw=12.0, pitch=5.0)

        def mid(L):
            return {"item": "spear", "wrist": K.offset(L, base, "R", (-0.16, -0.24, -0.10)),
                    "dir": gp._n(np.array([0.06, -0.06, 1.0]))}

        def low(L):
            return {"item": "spear", "wrist": K.offset(L, base, "R", (-0.17, -0.48, -0.16)),
                    "dir": gp._n(np.array([0.07, 0.06, 1.0]))}

        def hit(L):
            w = K.offset(L, base, "R", (-0.16, -0.42, 0.22))
            return {"item": "spear", "wrist": w, "dir": gp._n(tgt - w)}
        keys_r = [(0, None), (5, mid), (9, low), (K_HIT, hit), (K_HIT + 3, hit), (23, mid), (N_STRIKE, None)]
        label = "underarm thrust at the belly, back to overarm"
    keys = {"R": keys_r,
            "L": [(0, None), (K_HIT, _aspis(a0, hips0, 0.04, 0.0, (0.2, 0, 1))), (N_STRIKE - 6, _aspis(a0, hips0, 0.0)),
                  (N_STRIKE, None)]}
    fr, rep = K.keyed_frames(N_STRIKE, body, keys, base, dense="spear")
    tip = K.ends(G(fr[K_HIT]), "spear")[1]
    print("thrust", var, "tip at contact", np.round(tip, 3), "aim", tgt, flush=True)
    return K.write(CULT, f"thrust_{var}", fr, "strike", label, ITEMS, base="hoplite_guard", board=BOARD,
                   release=round(K_HIT / N_STRIKE, 4), events={"contact": K_HIT},
                   extra={"state": "combat (3)", "aim_m": [round(float(x), 3) for x in tip]})


def shield_push():
    """Othismos: the left shoulder set into the board, a step in and a heave forward, the spear held
    high and back out of the way, back to the guard."""
    base = P("hoplite_guard")
    gb = G(base)
    a0 = gb[B.names["LeftHand_d"]][:3, 3]
    hips0 = gb[K.HI][:3, 3]
    body = strike_body(base, step=0.26, lunge=0.08, yaw=-8.0, pitch=10.0, wind_yaw=4.0)

    def aspis(dz, dy):
        return lambda L: {"wrist": a0 + (G(L)[K.HI][:3, 3] - hips0) * np.array([1, 0, 1]) + np.array([0.02, dy, dz]),
                          "face": gp._n(np.array([0.1, 0.05, 1.0])), "up": (0, 1, 0), "pole": None}

    def spear(L):
        return {"item": "spear", "wrist": K.offset(L, base, "R", (-0.04, 0.02, -0.06)), "dir": gp._n(np.array([-0.06, -0.12, 1.0])),
                "pole": K.offset(L, base, "R", (-0.24, -0.22, -0.26))}
    keys = {"L": [(0, None), (7, aspis(-0.04, 0.0)), (K_HIT, aspis(0.14, 0.02)), (K_HIT + 4, aspis(0.12, 0.02)),
                  (24, aspis(0.02, 0.0)), (N_STRIKE, None)],
            "R": [(0, None), (K_HIT, spear), (N_STRIKE, None)]}
    fr, rep = K.keyed_frames(N_STRIKE, body, keys, base, dense="spear")
    return K.write(CULT, "shield_push", fr, "strike", "othismos: shoulder in the board, heave", ITEMS,
                   base="hoplite_guard", board=BOARD, release=round(K_HIT / N_STRIKE, 4), events={"contact": K_HIT},
                   extra={"state": "combat (3)"})


def impact():
    """Struck on the board: he takes it on the shoulder, gives a half step on the right foot, the
    spear point jolts up, then he settles back into the guard."""
    base = P("hoplite_guard")
    gb = G(base)
    a0 = gb[B.names["LeftHand_d"]][:3, 3]
    hips0 = gb[K.HI][:3, 3]
    ft = feet_of(base)
    n = 30
    fR1 = K.moved(ft["R"], (0.0, 0.0, -0.12))
    hz = [(0, 0.0), (5, -0.07), (10, -0.09), (22, -0.02), (n, 0.0)]
    yw = [(0, 0.0), (5, 7.0), (12, 4.0), (n, 0.0)]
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

    def aspis(dz, dy, fx):
        return lambda L: {"wrist": a0 + (G(L)[K.HI][:3, 3] - hips0) * np.array([1, 0, 1]) + np.array([0.0, dy, dz]),
                          "face": gp._n(np.array([fx, 0.1, 1.0])), "up": (0, 1, 0), "pole": None}

    def spear(dy, dz, d):
        return lambda L: {"item": "spear", "wrist": K.offset(L, base, "R", (0.0, dy, dz)), "dir": gp._n(np.array(d, float)),
                          "pole": K.offset(L, base, "R", (-0.21, dy - 0.25, dz - 0.23))}
    keys = {"L": [(0, None), (4, aspis(0.02, -0.07, 0.05)), (12, aspis(0.01, -0.04, 0.12)), (n, None)],
            "R": [(0, None), (5, spear(0.03, -0.05, (0.06, -0.05, 1.0))), (14, spear(0.0, 0.0, OVER_D)), (n, None)]}
    fr, rep = K.keyed_frames(n, body, keys, base)
    return K.write(CULT, "impact", fr, "once", "struck on the board", ITEMS, base="hoplite_guard", board=BOARD,
                   extra={"state": "combat (3)"}, events={"hit": 2})


def death():
    """Struck on the helmet: the knees go, he sits down hard and falls on his back (death_c). The
    spear comes down from overarm to upright as he sits, so it lies back over his head; the board
    stays on the arm and comes to rest on his chest."""
    base = P("hoplite_guard")
    gb = G(base)
    a0 = gb[B.names["LeftHand_d"]][:3, 3]
    w0 = gb[B.names["RightHand_d"]][:3, 3]
    hips0 = gb[K.HI][:3, 3]

    def spear(dy, d):
        return lambda L: {"item": "spear", "wrist": w0 + (G(L)[K.HI][:3, 3] - hips0) + np.array([0.0, dy, -0.06]),
                          "dir": gp._n(np.array(d, float))}

    def aspis(dy, dz):
        return lambda L: {"wrist": a0 + (G(L)[K.HI][:3, 3] - hips0) + np.array([-0.02, dy, dz]),
                          "face": gp._n(np.array([0.0, 0.3, 1.0])), "up": (0, 1, 0), "pole": None}
    keys = {"R": [(0, None), (20, None)],   # the spear stays overarm: on his back it points up past his feet
            "L": [(0, None), (10, aspis(0.0, -0.02)), (20, aspis(0.02, -0.06))]}
    return K.death(CULT, "hoplite_guard", ITEMS, keys, shield="aspis",
                   label="Death: struck on the helmet, sits down hard, falls on his back")


ALL = {"poses": make_poses, "relaxed_idle_a": lambda: relaxed_idle("a"), "relaxed_idle_b": lambda: relaxed_idle("b"),
       "relaxed_shout": relaxed_shout, "march_walk": lambda: march("walk"), "march_run": lambda: march("run"),
       "guard": guard, "run": run, "thrust_over": lambda: thrust("over"), "thrust_under": lambda: thrust("under"),
       "shield_push": shield_push, "impact": impact, "death": death}

if __name__ == "__main__":
    names = sys.argv[1:] or list(ALL)
    res = {}
    for nm in names:
        r = ALL[nm]()
        if isinstance(r, dict) and "ok" in r:
            res[nm] = "OK" if r["ok"] else "FAIL: " + "; ".join(r["fails"])
    for k, v in res.items():
        print(f"{k:16s} {v}", flush=True)
