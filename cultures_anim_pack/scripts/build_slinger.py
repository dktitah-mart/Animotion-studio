"""Cascadeur Lite 0.52 (6/6): Balearic slinger.

The sling (props.gd "sling", RightHand, BLADE_DOWN, grip 0.97: held at the top of its cords, the
pouch hanging below) and the stone pouch on the back (props.gd "stone_pouch", not checked: the
body has no Back bone in the pack). In melee the sling is hidden and he fights with the pugio
(props.gd "pugio"; his inventory "knife" is drawn as the pugio), as the archer does.

The throw is one overhand whirl: the arm swings down and back, up behind the shoulder and over the
top like a bowler's, the pouch trailing the hand and whipping past it at the release (frame 22,
squad.gd SHOT_CLIPS "sling"), then the follow-through down in front and back to the ready stance.
A rigid prop cannot spin round the fingers, so the pouch goes round with the whole arm.

Their look against the Romans at 35 m: no shield, no armour; side-on, the left hand out at the
target, the sling hanging by the right leg; the big overhead arm circle of the throw; a light,
long, bouncing stride with the left arm swinging.

Poses (cascadeur_lite/poses/slinger): slinger_ready, slinger_relaxed, slinger_march, slinger_guard.
Clips (clips_glb/slinger):
  relaxed   relaxed_idle_a (the sling swinging idly from the hand), relaxed_idle_b (looks along the
            line, a hand to the stone bag), relaxed_shout (sling up overhead);
  march     march_walk, march_run;
  ranged    ready (loop), sling (the throw, release at frame 22), run;
  melee     guard (pugio, wide and low), thrust, slash, impact, death.

Usage: build_slinger.py [clip ...]   (no args: all)
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import culture_kit as K  # noqa: E402
from culture_kit import B, G, X, Y, Z, gp, copy_loc, rotw, plant_feet, feet_of, track  # noqa: E402
import build_archer as A  # noqa: E402

CULT = "slinger"
SL = "sling"
DAG = "pugio"
RANGED = [SL]
MELEE = [DAG]
K.set_guard_items(CULT, MELEE)

FEET = {"L": (0.06, 0.14, -20), "R": (-0.06, -0.14, -45)}
HANG = gp._n(np.array([0.0, 1.0, -0.1]))           # the sling hanging, the pouch a little forward
READY_SPEC = {"base": "relaxed", "pelvis": (-18, 0, 0), "trunk": (-8, 0, 0), "feet": FEET,
              "right": {"item": SL, "wrist": (-0.27, 0.95, 0.0), "dir": HANG},
              "left": {"kind": "free", "wrist": (0.18, 1.22, 0.42), "pole": (0.40, 1.0, 0.1)}}
RELAXED_SPEC = {"base": "relaxed", "right": {"item": SL, "wrist": (-0.27, 0.92, 0.05), "dir": HANG}}
MARCH_SPEC = {"base": "relaxed",
              "right": {"item": SL, "wrist": (-0.25, 1.00, 0.16), "dir": gp._n(np.array([0.0, 1.0, -0.25]))}}
GUARD_SPEC = {"hips": (0, -0.10, 0), "trunk": (-8, 7, 0),
              "feet": {"L": (0.09, 0.10, 0), "R": (-0.09, -0.10, -20)},
              "right": {"item": DAG, "wrist": (-0.25, 1.04, 0.30), "dir": gp._n(np.array([0.0, 0.3, 1.0])),
                        "pole": (-0.40, 0.92, 0.0)},
              "left": {"kind": "free", "wrist": (0.22, 1.12, 0.34), "pole": (0.42, 0.95, 0.1)},
              "look": (0, 1.55, 3.0)}


def make_poses():
    for name, spec in (("slinger_ready", READY_SPEC), ("slinger_relaxed", RELAXED_SPEC),
                       ("slinger_march", MARCH_SPEC), ("slinger_guard", GUARD_SPEC)):
        L, rep = K.pose(spec)
        K.save_pose(L, CULT, name, label=name.replace("_", " "))
        print(name, {s: {k: v for k, v in r.items() if k in ("wrist_error_mm", "over_deg", "roll")}
                     for s, r in rep.items()}, flush=True)


def P(name):
    return K.load_pose(CULT, name)


def sling_key(wrist_rel, d, pole_rel=None):
    return lambda L: {"item": SL, "wrist": K.rel_target(L, wrist_rel), "dir": gp._n(np.array(d, float)),
                      "pole": None if pole_rel is None else K.rel_target(L, pole_rel)}


def free(side, rel, pole_rel):
    return lambda L: {"kind": "free", "wrist": K.rel_target(L, rel), "pole": K.rel_target(L, pole_rel)}


# --------------------------------------------------------------------------- relaxed
def relaxed_idle(var):
    base = P("slinger_relaxed")
    ft = feet_of(base)
    n = 100 if var == "a" else 120
    if var == "a":                          # the sling swung idly back and forth from the hand
        def body(k):
            u = k / n
            s = math.sin(2 * math.pi * u)
            L = copy_loc(base)
            L[K.HI][0] = K.hips_pos(L) + np.array([0.02 * s, -0.004 * abs(s), 0.0])
            rotw(L, "Hips", Z, -1.6 * s)
            rotw(L, "Spine1", Y, 2.0 * s)
            rotw(L, "Spine1", X, -0.8 * math.sin(2 * math.pi * 3 * u) ** 2)
            rotw(L, "Neck", Y, -4.0 * s)
            plant_feet(L, ft)
            return L
        sw = lambda a: sling_key((-0.27, 0.92, 0.05 + 0.03 * a), (0.0, 1.0, -0.1 - 0.5 * a))  # noqa: E731
        keys = {"R": [(0, None), (12, sw(0.5)), (25, sw(-0.4)), (37, sw(0.6)), (50, sw(-0.5)), (62, sw(0.5)),
                      (75, sw(-0.4)), (88, sw(0.2)), (n, None)]}
        fr, rep = K.keyed_frames(n, body, keys, base, dense=SL)
        label = "swings the sling idly from the hand"
    else:                                   # looks along the line, the left hand to the stone bag
        def body(k):
            u = k / n
            look = 26.0 * math.sin(2 * math.pi * u) * math.sin(math.pi * u)
            L = copy_loc(base)
            rotw(L, "Neck", Y, -0.4 * look)
            rotw(L, "Head_d", Y, -0.6 * look)
            rotw(L, "Spine1", X, -0.8 * math.sin(2 * math.pi * 3 * u) ** 2)
            plant_feet(L, ft)
            return L
        bag = lambda dy: free("L", (0.20, 1.02 + dy, -0.06), (0.42, 1.05, -0.05))  # noqa: E731
        keys = {"L": [(0, None), (30, None), (48, bag(0.0)), (60, bag(0.03)), (72, bag(0.0)), (92, None), (n, None)]}
        fr, rep = K.keyed_frames(n, body, keys, base)
        label = "looks along the line, a hand to the stone bag"
    fr[-1] = copy_loc(fr[0])
    return K.write(CULT, f"relaxed_idle_{var}", fr, "loop", label, RANGED, base="slinger_relaxed",
                   extra={"state": "relaxed (1)"})


def relaxed_shout():
    """The cry: the sling thrust up overhead, shaken, the head back."""
    base = P("slinger_relaxed")
    ft = feet_of(base)
    n = 60

    def body(k):
        e = K.R.env(k / n, 0.22, 0.8)
        L = copy_loc(base)
        L[K.HI][0] = K.hips_pos(L) + np.array([0.0, -0.012 * e, 0.0])
        rotw(L, "Spine1", X, -5.0 * e)
        rotw(L, "Spine2", X, -4.0 * e)
        rotw(L, "Neck", X, -15.0 * e)
        plant_feet(L, ft)
        return L
    up = lambda dy, lean: sling_key((-0.20, 1.80 + dy, 0.18), (lean, 1.0, -0.2), (-0.45, 1.45, 0.05))  # noqa: E731
    mid = sling_key((-0.30, 1.30, 0.25), (0.0, 1.0, -0.2), (-0.45, 1.15, 0.0))
    keys = {"R": [(0, None), (9, mid), (16, up(0.0, 0.0)), (23, up(0.06, -0.2)), (30, up(0.02, 0.2)),
                  (37, up(0.06, -0.2)), (44, up(0.0, 0.0)), (51, mid), (n, None)]}
    fr, rep = K.keyed_frames(n, body, keys, base, dense=SL)
    return K.write(CULT, "relaxed_shout", fr, "once", "cry: sling up overhead", RANGED, base="slinger_relaxed",
                   extra={"state": "relaxed (1)"}, events={"shout": 23})


# --------------------------------------------------------------------------- march
def march(kind):
    carry = P("slinger_march")
    if kind == "walk":     # long, light, bouncing stride, the left arm swinging free
        fr, move = K.gait("walk", carry, stride=1.08, lift=1.1, period=26, hips_dy=-0.006, bounce=0.016,
                          sway=0.010, lean=3.0, twist=4.0, swing=(3.0, 9.0), head=-1.0)
    else:
        fr, move = K.gait("run", carry, stride=1.05, lift=1.05, period=17, hips_dy=-0.012, bounce=0.014,
                          sway=0.010, lean=8.0, twist=3.0, swing=(4.0, 11.0), head=4.0)
    return K.write(CULT, f"march_{kind}", fr, "loop", f"march {kind}, sling in the hand", RANGED,
                   move=round(move, 3), extra={"state": "march (2)", "carry_pose": "slinger_march"})


def run():
    carry = P("slinger_march")
    fr, move = K.gait("run", carry, stride=1.1, lift=1.05, period=17, hips_dy=-0.02, bounce=0.014, sway=0.010,
                      lean=9.0, twist=3.0, swing=(4.0, 12.0), head=6.0)
    return K.write(CULT, "run", fr, "loop", "run, sling in the hand", RANGED, move=round(move, 3),
                   extra={"state": "combat (3)", "carry_pose": "slinger_march"})


# --------------------------------------------------------------------------- ranged
def ready():
    base = P("slinger_ready")
    fr = K.breath(base, n=60, bob=0.008, pitch=1.0, sway=0.008, head=2.5, arms=0.8)
    return K.write(CULT, "ready", fr, "loop", "ready, side-on, sling hanging loaded", RANGED, base="slinger_ready",
                   extra={"state": "combat (3), ranged"})


def _rx(v, deg):
    a = math.radians(deg)
    x, y, z = v
    return np.array([x, y * math.cos(a) - z * math.sin(a), y * math.sin(a) + z * math.cos(a)])


def throw():
    """One overhand whirl: arm angle phi round the shoulder (0 hanging, 90 back, 180 overhead, 225 up
    and forward at the release), the pouch trailing by lag and whipping through at the release."""
    base = P("slinger_ready")
    ft = feet_of(base)
    n, rel = 38, 22
    gb = G(base)
    sh0 = gb[B.names["RightArm"]][:3, 3]
    v0 = gb[B.names["RightHand_d"]][:3, 3] - sh0
    phi = [(0, 0.0), (6, 40.0), (14, 120.0), (rel, 225.0), (30, 320.0), (n, 360.0)]
    lag = [(0, 0.0), (6, 15.0), (14, 35.0), (19, 30.0), (rel, 0.0), (27, -25.0), (33, -10.0), (n, 0.0)]
    yaw = [(0, 0.0), (8, -12.0), (15, -18.0), (rel, 14.0), (28, 18.0), (n, 0.0)]
    pit = [(0, 0.0), (14, -3.0), (rel, 6.0), (28, 8.0), (n, 0.0)]
    hy = [(0, 0.0), (14, -0.01), (rel, -0.03), (28, -0.035), (n, 0.0)]

    def body(k):
        L = copy_loc(base)
        L[K.HI][0] = K.hips_pos(L) + np.array([0.0, float(track(hy, k)), 0.0])
        K.turn_trunk(L, float(track(yaw, k)), float(track(pit, k)))
        rotw(L, "Neck", Y, -0.6 * float(track(yaw, k)))
        plant_feet(L, ft)
        return L

    def arm(k):
        def f(L):
            g = G(L)
            sh = g[B.names["RightArm"]][:3, 3]
            p = float(track(phi, k))
            s2 = math.sin(math.radians(p) / 2) ** 2
            v = _rx(v0, p) * (1.0 + 0.12 * s2) + np.array([-0.10 * s2, 0.0, 0.0])
            pouch = _rx(np.array([0.0, -1.0, 0.0]), p - float(track(lag, k)))
            return {"item": SL, "wrist": sh + v, "dir": gp._n(-pouch), "pole": sh + np.array([-0.40, 0.0, -0.05])}
        return f
    a0 = gb[B.names["LeftHand_d"]][:3, 3]
    lpole = (0.42, 1.0, 0.1)
    keys = {"R": [(0, None)] + [(k, arm(k)) for k in range(1, n)] + [(n, None)],
            "L": [(0, None), (10, free("L", (0.16, 1.34, 0.48), lpole)), (rel, free("L", (0.24, 1.02, 0.10), lpole)),
                  (30, free("L", (0.22, 1.05, 0.18), lpole)), (n, None)]}
    fr, rep = K.keyed_frames(n, body, keys, base, dense=SL)
    tip = K.ends(G(fr[rel]), SL)[0]
    print("sling pouch at release", np.round(tip, 3), "hand", np.round(G(fr[rel])[B.names["RightHand"]][:3, 3], 3), flush=True)
    return K.write(CULT, "sling", fr, "once", "overhand whirl, the stone loosed at frame 22", RANGED,
                   base="slinger_ready", release=round(rel / n, 4), events={"release": rel},
                   extra={"state": "combat (3), ranged", "pouch_at_release_m": [round(float(x), 3) for x in tip]})


ALL = {"poses": make_poses, "relaxed_idle_a": lambda: relaxed_idle("a"), "relaxed_idle_b": lambda: relaxed_idle("b"),
       "relaxed_shout": relaxed_shout, "march_walk": lambda: march("walk"), "march_run": lambda: march("run"),
       "guard": lambda: A.guard(CULT, "slinger_guard"), "ready": ready, "sling": throw, "run": run,
       "thrust": lambda: A.stab("thrust", CULT, "slinger_guard"), "slash": lambda: A.stab("slash", CULT, "slinger_guard"),
       "impact": lambda: A.impact(CULT, "slinger_guard"), "death": lambda: A.death(CULT, "slinger_guard")}

if __name__ == "__main__":
    names = sys.argv[1:] or list(ALL)
    res = {}
    for nm in names:
        r = ALL[nm]()
        if isinstance(r, dict) and "ok" in r:
            res[nm] = "OK" if r["ok"] else "FAIL: " + "; ".join(r["fails"])
    for k, v in res.items():
        print(f"{k:16s} {v}", flush=True)
