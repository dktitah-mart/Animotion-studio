"""Cascadeur Lite 0.52 (1/6): Punic / Libyan spearmen.

Long spear held underhand at the hip (props.gd "spear", prop_04, RightHand), the round aspis on the
left forearm (new item "aspis", socket LeftForeArm, the forearm through the porpax, the hand at the
rim's antilabe). Their look against the Romans at 35 m: a low, wide crouch behind a big round board
held square to the front, the long shaft reaching a body length past it; a slow, heavy, short-stepped
march with the spear upright.

Poses (cascadeur_lite/poses/libyan): libyan_guard, libyan_relaxed, libyan_march.
Clips (clips_glb/libyan):
  relaxed   relaxed_idle_a (weight on one leg), relaxed_idle_b (looks along the line), relaxed_shout
            (spear raised and shaken twice);
  march     march_walk (spear upright), march_run;
  combat    guard (loop), run (spear levelled, board up), thrust_a (underhand at the chest, a step in
            and back), thrust_b (over the board's rim at the face), shield_push (the aspis driven in
            with the shoulder), impact (struck on the board), death.

Usage: build_libyan.py [clip ...]   (no args: all)
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import culture_kit as K  # noqa: E402
from culture_kit import B, G, X, Y, Z, gp, copy_loc, rotw, plant_feet, feet_of, smooth, track  # noqa: E402

CULT = "libyan"
ITEMS = ["spear", "aspis"]
BOARD = ("spear", "aspis")
FWD = np.array([0.0, 0.0, 1.0])
SPEAR_D = gp._n(np.array([0.0, 0.12, 1.0]))          # the guard's shaft: level, the point a little up
K.set_guard_items(CULT, ITEMS)

GUARD_SPEC = {"hips": (0, -0.06, 0), "trunk": (-12, 6, 0),
              "right": {"item": "spear", "wrist": (-0.29, 0.98, 0.10), "dir": SPEAR_D},
              "left": {"kind": "aspis", "wrist": (0.03, 1.12, 0.33), "face": (0, 0, 1), "up": (0, 1, 0),
                       "pole": (0.29, 1.12, 0.25)},
              "look": (0, 1.5, 3.0)}
# relaxed: the spear upright, its butt on the ground by the right foot; the board on the hanging arm,
# its face out to his left
RELAXED_SPEC = {"base": "relaxed", "hips": (0, -0.03, 0),
                "right": {"item": "spear", "wrist": (-0.27, 0.87, 0.14), "dir": gp._n(np.array([-0.03, 1.0, 0.06]))},
                "left": {"kind": "aspis", "wrist": (0.30, 0.98, 0.30), "face": (1, -0.15, 0), "up": (0, 0.3, 1),
                         "pole": (0.26, 1.13, 0.04)}}
MARCH_SPEC = {"base": "relaxed",
              "right": {"item": "spear", "wrist": (-0.29, 1.10, 0.14), "dir": gp._n(np.array([0.06, 1.0, 0.2]))},
              "left": {"kind": "aspis", "wrist": (0.30, 1.00, 0.30), "face": (1, -0.15, 0), "up": (0, 0.3, 1),
                       "pole": (0.26, 1.14, 0.04)}}


def make_poses():
    out = {}
    for name, spec in (("libyan_guard", GUARD_SPEC), ("libyan_relaxed", RELAXED_SPEC), ("libyan_march", MARCH_SPEC)):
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
    base = P("libyan_relaxed")
    ft = feet_of(base)
    n = 90 if var == "a" else 120
    out = []
    for k in range(n + 1):
        u = k / n
        L = copy_loc(base)
        if var == "a":                      # settles on the right leg and back, the spear leans with him
            s = math.sin(2 * math.pi * u)
            L[K.HI][0] = K.hips_pos(L) + np.array([-0.03 * s, -0.012 * abs(s), 0.0])
            rotw(L, "Hips", Z, 2.0 * s)
            rotw(L, "Spine", Z, -1.4 * s)
            br = math.sin(2 * math.pi * 2 * u) ** 2
            rotw(L, "Spine1", X, -1.0 * br)
            rotw(L, "RightArm", Z, -2.5 * s)
            rotw(L, "Neck", Y, 6.0 * math.sin(2 * math.pi * u + 0.4) - 6.0 * math.sin(0.4))
        else:                               # looks down the line to his right, then left
            look = 28.0 * math.sin(2 * math.pi * u) * math.sin(math.pi * u)
            rotw(L, "Neck", Y, -0.4 * look)
            rotw(L, "Head_d", Y, -0.6 * look)
            K.turn_trunk(L, -0.2 * look)
            br = math.sin(2 * math.pi * 3 * u) ** 2
            rotw(L, "Spine1", X, -0.8 * br)
            L[K.HI][0] = K.hips_pos(L) + np.array([0.0, -0.004 * br, 0.0])
            rotw(L, "LeftArm", X, 3.0 * math.sin(math.pi * u) ** 2)      # the board hitched up
        plant_feet(L, ft)
        out.append(L)
    out[-1] = copy_loc(out[0])
    label = {"a": "weight on one leg", "b": "looks along the line"}[var]
    return K.write(CULT, f"relaxed_idle_{var}", out, "loop", label, ITEMS, base="libyan_relaxed",
                   extra={"state": "relaxed (1)"})


def relaxed_shout():
    """The spear lifted off the ground and shaken up twice over the head, the board raised."""
    base = P("libyan_relaxed")
    ft = feet_of(base)
    n = 48
    gb = G(base)
    w0 = gb[B.names["RightHand_d"]][:3, 3]
    up = gp._n(np.array([0.04, 1.0, 0.06]))

    def body(k):
        u = k / n
        e = K.R.env(u, 0.22, 0.8)
        L = copy_loc(base)
        L[K.HI][0] = K.hips_pos(L) + np.array([0.0, -0.02 * e, 0.01 * e])
        rotw(L, "Spine1", X, -6.0 * e)
        rotw(L, "Spine2", X, -4.0 * e)
        rotw(L, "Neck", X, -10.0 * e)
        plant_feet(L, ft)
        return L

    def hi(dy, dz):
        return lambda L: {"item": "spear", "wrist": w0 + np.array([0.06, dy, dz]), "dir": up,
                          "pole": w0 + np.array([0.02, dy - 0.28, dz + 0.12])}
    keys = {"R": [(0, None), (10, hi(0.26, 0.10)), (19, hi(0.42, 0.12)), (25, hi(0.32, 0.11)), (31, hi(0.44, 0.12)),
                  (38, hi(0.22, 0.08)), (n, None)]}
    fr, rep = K.keyed_frames(n, body, keys, base)
    return K.write(CULT, "relaxed_shout", fr, "once", "spear raised and shaken", ITEMS, base="libyan_relaxed",
                   extra={"state": "relaxed (1)"}, events={"shout": 19})


# --------------------------------------------------------------------------- march
def march(kind):
    carry = P("libyan_march")
    if kind == "walk":     # heavy and steady: short steps, slow, low, little bounce, a forward lean
        fr, move = K.gait("walk", carry, stride=0.85, lift=0.8, period=34, hips_dy=-0.025, bounce=0.006, sway=0.012,
                          lean=4.0, twist=3.0, swing=(2.0, 3.0))
    else:
        fr, move = K.gait("run", carry, stride=0.85, lift=0.85, period=22, hips_dy=-0.03, bounce=0.01, sway=0.01,
                          lean=8.0, twist=4.0, swing=(3.0, 5.0))
    return K.write(CULT, f"march_{kind}", fr, "loop", f"march {kind}, spear upright", ITEMS, move=round(move, 3),
                   extra={"state": "march (2)", "carry_pose": "libyan_march"})


# --------------------------------------------------------------------------- combat
def guard():
    base = P("libyan_guard")
    fr = K.breath(base, n=60, bob=0.01, pitch=1.4, sway=0.008, head=2.5, arms=1.0)
    return K.write(CULT, "guard", fr, "loop", "guard", ITEMS, base="libyan_guard", extra={"state": "combat (3)"})


def run():
    base = P("libyan_guard")
    fr, move = K.gait("run", base, stride=0.9, lift=0.9, period=22, hips_dy=-0.01, bounce=0.012, sway=0.008,
                      lean=2.0, twist=1.0, swing=(2.0, 1.0), head=8.0,
                      arm_fn=lambda L, z, u: rotw(L, "LeftArm", Y, 10.0))   # board 4 cm in: inside the guard's room
    return K.write(CULT, "run", fr, "loop", "run, spear levelled, board up", ITEMS, move=round(move, 3),
                   extra={"state": "combat (3)", "carry_pose": "libyan_guard"}, board=BOARD)


N_STRIKE, K_HIT = 30, 16              # 1.0 s, contact at 0.533


def strike_body(base, step=0.24, lunge=0.10, yaw=10.0, pitch=4.0, k_hit=K_HIT, n=N_STRIKE, wind_yaw=-6.0):
    """The body of a strike: wind up (trunk turned away), the left foot steps in (lifted, landed flat)
    and the hips go with it into the blow, then the foot steps back to its place; the right foot stays."""
    ft = feet_of(base)
    fL1 = K.moved(ft["L"], (0.0, 0.0, step))
    k_s0, k_s1, k_b0, k_b1 = 3, k_hit - 3, k_hit + 6, n - 3
    hz = [(0, 0.0), (k_hit - 2, step * 0.55 + lunge), (k_hit + 3, step * 0.55 + lunge), (k_b1, 0.0), (n, 0.0)]
    hy = [(0, 0.0), (5, 0.01), (k_hit, -0.03), (k_hit + 5, -0.025), (n, 0.0)]
    yw = [(0, 0.0), (6, wind_yaw), (k_hit, yaw), (k_hit + 4, yaw), (n - 4, 0.0), (n, 0.0)]
    pt = [(0, 0.0), (6, -2.0), (k_hit, pitch), (k_hit + 4, pitch), (n - 4, 0.0), (n, 0.0)]

    def body(k):
        L = copy_loc(base)
        L[K.HI][0] = K.hips_pos(L) + np.array([0.0, float(track(hy, k)), float(track(hz, k))])
        K.turn_trunk(L, float(track(yw, k)), float(track(pt, k)))
        if k <= k_s0:
            fl = ft["L"]
        elif k < k_s1:
            fl = K.step_foot(ft["L"], fL1, (k - k_s0) / (k_s1 - k_s0))
        elif k <= k_b0:
            fl = fL1
        elif k < k_b1:
            fl = K.step_foot(fL1, ft["L"], (k - k_b0) / (k_b1 - k_b0))
        else:
            fl = ft["L"]
        plant_feet(L, {"L": fl, "R": ft["R"]})
        return L
    return body


def thrust(var):
    base = P("libyan_guard")
    gb = G(base)
    w0 = gb[B.names["RightHand_d"]][:3, 3]
    a0 = gb[B.names["LeftHand_d"]][:3, 3]
    hips0 = gb[K.HI][:3, 3]
    if var == "a":         # underhand, from the hip at the chest: the shaft slides forward through the fist
        tgt = np.array([-0.20, 1.28, 2.35])
        body = strike_body(base)
        def back(L):
            return {"item": "spear", "wrist": K.offset(L, base, "R", (0.0, 0.03, -0.22)), "dir": gp._n(np.array([0.02, 0.10, 1.0]))}
        def hit(L):
            w = K.offset(L, base, "R", (0.08, 0.10, 0.36))
            return {"item": "spear", "wrist": w, "dir": gp._n(tgt - w)}
        label = "underhand thrust at the chest"
    else:                  # over the rim at the face: the fist comes up beside the board
        tgt = np.array([-0.22, 1.58, 2.25])
        body = strike_body(base, step=0.2, lunge=0.08, yaw=12.0, pitch=2.0)
        def back(L):
            return {"item": "spear", "wrist": K.offset(L, base, "R", (-0.01, -0.03, -0.20)), "dir": gp._n(np.array([0.0, 0.04, 1.0]))}
        def hit(L):
            w = K.offset(L, base, "R", (0.04, 0.14, 0.34))
            return {"item": "spear", "wrist": w, "dir": gp._n(tgt - w)}
        label = "rising thrust at the face, beside the rim"

    def aspis(dz, dy=0.0, face=(0, 0, 1)):
        return lambda L: {"wrist": a0 + (G(L)[K.HI][:3, 3] - hips0) * np.array([1, 0, 1]) + np.array([0.0, dy, dz]),
                          "face": gp._n(np.array(face, float)), "up": (0, 1, 0), "pole": None}
    keys = {"R": [(0, None), (7, back), (K_HIT, hit), (K_HIT + 3, hit), (N_STRIKE, None)],
            "L": [(0, None), (K_HIT, aspis(0.04, 0.0, (-0.10, 0, 1))), (N_STRIKE - 6, aspis(0.0)), (N_STRIKE, None)]}
    fr, rep = K.keyed_frames(N_STRIKE, body, keys, base, dense="spear")
    tip = K.ends(G(fr[K_HIT]), "spear")[1]
    print("thrust", var, "tip at contact", np.round(tip, 3), "aim", tgt, flush=True)
    return K.write(CULT, f"thrust_{var}", fr, "strike", label, ITEMS, base="libyan_guard", board=BOARD,
                   release=round(K_HIT / N_STRIKE, 4), events={"contact": K_HIT},
                   extra={"state": "combat (3)", "aim_m": [round(float(x), 3) for x in tip]})


def shield_push():
    """The aspis driven in with the left shoulder behind it: a step in, the board punched 25 cm forward
    and a little up, back to the guard. The spear stays levelled at the hip."""
    base = P("libyan_guard")
    gb = G(base)
    a0 = gb[B.names["LeftHand_d"]][:3, 3]
    hips0 = gb[K.HI][:3, 3]
    body = strike_body(base, step=0.26, lunge=0.06, yaw=-6.0, pitch=6.0, wind_yaw=5.0)

    def aspis(dz, dy):
        return lambda L: {"wrist": a0 + (G(L)[K.HI][:3, 3] - hips0) * np.array([1, 0, 1]) + np.array([0.02, dy, dz]),
                          "face": gp._n(np.array([0.0, 0.08, 1.0])), "up": (0, 1, 0), "pole": None}

    def spear(L):        # the point swung out to his right, clear of the board coming across
        return {"item": "spear", "wrist": K.offset(L, base, "R", (-0.03, -0.02, 0.0)), "dir": gp._n(np.array([-0.11, 0.08, 1.0]))}
    keys = {"L": [(0, None), (7, aspis(-0.06, 0.0)), (K_HIT, aspis(0.16, 0.04)), (K_HIT + 4, aspis(0.14, 0.03)),
                  (24, aspis(0.02, 0.0)), (N_STRIKE, None)],
            "R": [(0, None), (K_HIT, spear), (N_STRIKE, None)]}
    fr, rep = K.keyed_frames(N_STRIKE, body, keys, base, dense="spear")
    return K.write(CULT, "shield_push", fr, "strike", "aspis driven in with the shoulder", ITEMS, base="libyan_guard",
                   board=BOARD, release=round(K_HIT / N_STRIKE, 4), events={"contact": K_HIT}, extra={"state": "combat (3)"})


def impact():
    """Struck on the board: it is knocked back against him, he gives a half step on the right foot and
    the spear point drops, then he settles back into the guard."""
    base = P("libyan_guard")
    gb = G(base)
    a0 = gb[B.names["LeftHand_d"]][:3, 3]
    hips0 = gb[K.HI][:3, 3]
    ft = feet_of(base)
    n = 30
    fR1 = K.moved(ft["R"], (0.0, 0.0, -0.12))
    hz = [(0, 0.0), (5, -0.07), (10, -0.09), (22, -0.02), (n, 0.0)]
    yw = [(0, 0.0), (5, 8.0), (12, 5.0), (n, 0.0)]
    pt = [(0, 0.0), (4, -7.0), (12, -3.0), (n, 0.0)]

    def body(k):
        L = copy_loc(base)
        L[K.HI][0] = K.hips_pos(L) + np.array([0.0, float(track([(0, 0.0), (6, 0.012), (14, -0.01), (n, 0.0)], k)),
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
                          "face": gp._n(np.array([fx, 0.15, 1.0])), "up": (0, 1, 0), "pole": None}

    def spear(dy, dz, d):
        return lambda L: {"item": "spear", "wrist": K.offset(L, base, "R", (0.0, dy, dz)), "dir": gp._n(np.array(d, float))}
    keys = {"L": [(0, None), (4, aspis(0.02, -0.07, -0.12)), (12, aspis(0.01, -0.04, -0.05)), (n, None)],
            "R": [(0, None), (5, spear(-0.04, -0.04, (0.12, -0.05, 1.0))), (14, spear(0.0, 0.0, SPEAR_D)), (n, None)]}
    fr, rep = K.keyed_frames(n, body, keys, base)
    return K.write(CULT, "impact", fr, "once", "struck on the board", ITEMS, base="libyan_guard", board=BOARD,
                   extra={"state": "combat (3)"}, events={"hit": 2})


def death():
    """Struck on the helmet: the knees go, he sits down hard and falls on his back (the hastatus'
    death_c). The spear comes up to the vertical as he sits, so it lies back over his head on the
    ground; the board stays on the arm and comes to rest on his chest, face up."""
    base = P("libyan_guard")
    gb = G(base)
    a0 = gb[B.names["LeftHand_d"]][:3, 3]
    hips0 = gb[K.HI][:3, 3]

    w0 = gb[B.names["RightHand_d"]][:3, 3]

    def spear(dy, d):        # the fist goes down with him (the hips' full drop), the spear comes upright
        return lambda L: {"item": "spear", "wrist": w0 + (G(L)[K.HI][:3, 3] - hips0) + np.array([0.04, dy, -0.02]),
                          "dir": gp._n(np.array(d, float))}

    def aspis(dy, dz):
        return lambda L: {"wrist": a0 + (G(L)[K.HI][:3, 3] - hips0) + np.array([-0.02, dy, dz]),
                          "face": gp._n(np.array([0.0, 0.3, 1.0])), "up": (0, 1, 0), "pole": None}
    keys = {"R": [(0, None), (9, spear(0.02, (0.05, 0.7, 0.7))), (20, spear(0.10, (0.05, 1.0, 0.1)))],
            "L": [(0, None), (10, aspis(0.0, -0.02)), (20, aspis(0.02, -0.06))]}
    return K.death(CULT, "libyan_guard", ITEMS, keys, shield="aspis",
                   label="Death: struck on the helmet, sits down hard, falls on his back")


ALL = {"poses": make_poses, "relaxed_idle_a": lambda: relaxed_idle("a"), "relaxed_idle_b": lambda: relaxed_idle("b"),
       "relaxed_shout": relaxed_shout, "march_walk": lambda: march("walk"), "march_run": lambda: march("run"),
       "guard": guard, "run": run, "thrust_a": lambda: thrust("a"), "thrust_b": lambda: thrust("b"),
       "shield_push": shield_push, "impact": impact, "death": death}

if __name__ == "__main__":
    names = sys.argv[1:] or list(ALL)
    res = {}
    for nm in names:
        r = ALL[nm]()
        if isinstance(r, dict) and "ok" in r:
            res[nm] = "OK" if r["ok"] else "FAIL: " + "; ".join(r["fails"])
    for k, v in res.items():
        print(f"{k:16s} {v}")
