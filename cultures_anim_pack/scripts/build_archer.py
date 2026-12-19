"""Cascadeur Lite 0.52 (5/6): archer.

The bow (props.gd "bow", LeftHand, point up, grip_x -0.15) gripped in the left fist, seated as the
game seats it: with the studio correction of data/anim_fix.json (items.bow, AnimFix.item_xf), so
the string faces the archer and the right hand draws it to the jaw. The game pulls the string to
RightHand by its shader until the release frame of "shoot" (meta release), so the right hand rests
on the string in the ready pose and goes to the jaw at full draw. In melee the hand bow is hidden
and the archer fights with the pugio (props.gd "pugio", RightHand, slot melee), bow on the back.

Their look against the Romans at 35 m: no shield; turned side-on with the bow arm straight out at
the target; a light, quick, upright walk with the free right arm swinging; a low crouched knife
guard in melee.

Poses (cascadeur_lite/poses/archer): archer_ready (bow low in front, arrow on the string),
archer_relaxed (bow hanging at the left side), archer_march (bow sloped forward in the left hand),
archer_guard (pugio, crouched, left hand open in front).
Clips (clips_glb/archer):
  relaxed   relaxed_idle_a (weight from foot to foot, the bow tip swinging), relaxed_idle_b (looks
            along the line, the right hand at the quiver strap), relaxed_shout (bow up overhead);
  march     march_walk, march_run (bow in the hand);
  ranged    ready (loop), shoot (raise, draw to the jaw, release at frame 20, back to ready),
            volley (high arc, release at frame 27), nock (an arrow from the quiver over the right
            shoulder onto the string), run (bow in the hand);
  melee     guard (pugio), thrust, slash, impact, death.

Usage: build_archer.py [clip ...]   (no args: all)
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import culture_kit as K  # noqa: E402
from culture_kit import B, G, X, Y, Z, gp, copy_loc, rotw, plant_feet, feet_of, track  # noqa: E402
from build_libyan import strike_body, N_STRIKE, K_HIT  # noqa: E402

CULT = "archer"
BOW = "bow"
DAG = "pugio"
RANGED = [BOW]
MELEE = [DAG]
K.set_guard_items(CULT, MELEE)

FEET = {"L": (0.05, 0.12, -20), "R": (-0.05, -0.12, -40)}     # the shooting stance, left foot to the target
READ_L = (0.14, 1.06, 0.42)
READ_UP = (0.3, 1.0, 0.2)
READ_R = (0.04, 1.12, 0.33)                                   # on the string at the nock
R_POLE = (-0.35, 1.0, 0.0)
JAW = (-0.02, 1.52, 0.0)
JAW_POLE = (-0.45, 1.4, -0.2)
AIM_L = (0.10, 1.44, 0.64)
AIM_UP = (-0.15, 1.0, 0.05)
HIGH_L = (0.08, 1.74, 0.56)
HIGH_UP = (-0.1, 0.8, -0.6)


def _sub(a, b):
    return [float(x) - float(y) for x, y in zip(a, b)]


READY_SPEC = {"base": "relaxed", "pelvis": (-15, 0, 0), "trunk": (-10, 0, 0), "feet": FEET,
              "left": {"kind": "bow", "item": BOW, "wrist": READ_L, "up": READ_UP, "toward": _sub(READ_R, READ_L)},
              "right": {"kind": "free", "wrist": READ_R, "pole": R_POLE}}
RELAXED_SPEC = {"base": "relaxed",
                "left": {"kind": "bow", "item": BOW, "wrist": (0.30, 0.88, 0.10), "up": (-0.3, 1, 0.5),
                         "toward": (-0.5, 0, -0.87)}}
MARCH_SPEC = {"base": "relaxed",
              "left": {"kind": "bow", "item": BOW, "wrist": (0.30, 0.95, 0.20), "up": (-0.2, 0.45, 0.85),
                       "toward": (0, -0.3, -1)}}
GUARD_SPEC = {"hips": (0, -0.07, 0), "trunk": (-10, 8, 0),
              "feet": {"L": (0.06, 0.10, 0), "R": (-0.06, -0.08, -15)},
              "right": {"item": DAG, "wrist": (-0.20, 1.08, 0.30), "dir": gp._n(np.array([0.0, 0.35, 1.0])),
                        "pole": (-0.38, 0.95, 0.0)},
              "left": {"kind": "free", "wrist": (0.20, 1.18, 0.32), "pole": (0.40, 1.0, 0.1)},
              "look": (0, 1.55, 3.0)}


def make_poses():
    out = {}
    for name, spec in (("archer_ready", READY_SPEC), ("archer_relaxed", RELAXED_SPEC),
                       ("archer_march", MARCH_SPEC), ("archer_guard", GUARD_SPEC)):
        L, rep = K.pose(spec)
        K.save_pose(L, CULT, name, label=name.replace("_", " "))
        out[name] = L
        print(name, {s: {k: v for k, v in r.items() if k in ("wrist_error_mm", "over_deg", "roll")}
                     for s, r in rep.items()}, flush=True)
    return out


def P(name):
    return K.load_pose(CULT, name)


def bow(lw, up, rw):
    """The bow key: the left wrist at lw, the bow along up, the string toward rw (hips-relative)."""
    return lambda L: {"kind": "bow", "item": BOW, "wrist": K.rel_target(L, lw), "up": gp._n(np.array(up, float)),
                      "toward": gp._n(np.array(_sub(rw, lw)))}


def bow_t(lw, up, toward):
    """The bow key with the string's side given directly (hips-relative wrist)."""
    return lambda L: {"kind": "bow", "item": BOW, "wrist": K.rel_target(L, lw), "up": gp._n(np.array(up, float)),
                      "toward": gp._n(np.array(toward, float))}


def hand(rw, pole=R_POLE):
    return lambda L: {"kind": "free", "wrist": K.rel_target(L, rw), "pole": K.rel_target(L, pole)}


def along(a, b, s):
    a, b = np.array(a, float), np.array(b, float)
    return tuple(a + (b - a) * s)


# --------------------------------------------------------------------------- relaxed
def relaxed_idle(var):
    base = P("archer_relaxed")
    ft = feet_of(base)
    n = 110 if var == "a" else 120
    if var == "a":                          # weight from foot to foot, the bow tip swinging
        def body(k):
            u = k / n
            s = math.sin(2 * math.pi * u)
            L = copy_loc(base)
            L[K.HI][0] = K.hips_pos(L) + np.array([0.025 * s, -0.005 * abs(s), 0.0])
            rotw(L, "Hips", Z, -2.0 * s)
            rotw(L, "Spine", Z, 1.6 * s)
            rotw(L, "Spine1", Y, 2.5 * s)
            rotw(L, "LeftArm", X, 5.0 * math.sin(2 * math.pi * 2 * u))
            rotw(L, "RightArm", X, -3.0 * (math.sin(2 * math.pi * 2 * u + 1.0) - math.sin(1.0)))
            rotw(L, "Spine1", X, -0.8 * math.sin(2 * math.pi * 3 * u) ** 2)
            rotw(L, "Neck", Y, -5.0 * s)
            plant_feet(L, ft)
            return L
        fr = [body(k) for k in range(n + 1)]
        label = "weight from foot to foot, the bow swinging"
    else:                                   # looks along the line, the right hand to the quiver strap
        def body(k):
            u = k / n
            look = 28.0 * math.sin(2 * math.pi * u) * math.sin(math.pi * u)
            L = copy_loc(base)
            rotw(L, "Neck", Y, -0.4 * look)
            rotw(L, "Head_d", Y, -0.6 * look)
            rotw(L, "Spine1", X, -0.8 * math.sin(2 * math.pi * 3 * u) ** 2)
            plant_feet(L, ft)
            return L
        strap = (lambda dy: lambda L: {"kind": "free", "wrist": K.rel_target(L, (0.04, 1.32 + dy, 0.14)),
                                       "pole": K.rel_target(L, (-0.30, 1.05, 0.05))})
        keys = {"R": [(0, None), (30, None), (50, strap(0.0)), (64, strap(0.04)), (78, strap(0.0)), (98, None), (n, None)]}
        fr, rep = K.keyed_frames(n, body, keys, base)
        label = "looks along the line, a hand to the quiver strap"
    fr[-1] = copy_loc(fr[0])
    return K.write(CULT, f"relaxed_idle_{var}", fr, "loop", label, RANGED, base="archer_relaxed",
                   extra={"state": "relaxed (1)"})


def relaxed_shout():
    """The cry: the bow thrust up overhead in the left fist, the right fist up, the head back."""
    base = P("archer_relaxed")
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

    def up(dy, lean):          # thrust up over the head, sloped forward
        return bow_t((0.20, 1.75 + dy, 0.25), (-0.2 + lean, 0.8, 0.6), (-0.5, 0, -0.87))
    lift = bow_t((0.30, 1.15, 0.28), (-0.3, 0.9, 0.5), (-0.5, 0, -0.87))

    def fist(dy):
        return hand((-0.24, 1.62 + dy, 0.18), (-0.45, 1.35, 0.05))
    keys = {"L": [(0, None), (10, lift), (17, up(0.0, 0.0)), (24, up(0.06, -0.05)), (31, up(0.02, 0.05)),
                  (38, up(0.06, -0.05)), (44, up(0.0, 0.0)), (51, lift), (n, None)],
            "R": [(0, None), (16, fist(0.0)), (24, fist(0.06)), (31, fist(0.0)), (38, fist(0.06)), (46, fist(-0.1)),
                  (n, None)]}
    fr, rep = K.keyed_frames(n, body, keys, base)
    return K.write(CULT, "relaxed_shout", fr, "once", "cry: bow up overhead", RANGED, base="archer_relaxed",
                   extra={"state": "relaxed (1)"}, events={"shout": 24})


# --------------------------------------------------------------------------- march
def march(kind):
    carry = P("archer_march")
    if kind == "walk":     # light and quick, upright, the free right arm swinging
        fr, move = K.gait("walk", carry, stride=0.95, lift=1.05, period=28, hips_dy=-0.005, bounce=0.010,
                          sway=0.012, lean=2.0, twist=3.0, swing=(6.0, 1.0), head=-1.0)
    else:
        fr, move = K.gait("run", carry, stride=0.95, lift=1.0, period=18, hips_dy=-0.015, bounce=0.012,
                          sway=0.010, lean=7.0, twist=3.0, swing=(8.0, 1.0), head=4.0)
    return K.write(CULT, f"march_{kind}", fr, "loop", f"march {kind}, bow in the hand", RANGED,
                   move=round(move, 3), extra={"state": "march (2)", "carry_pose": "archer_march"})


# --------------------------------------------------------------------------- ranged
def ready():
    base = P("archer_ready")
    fr = K.breath(base, n=60, bob=0.008, pitch=1.0, sway=0.008, head=2.5, arms=0.8)
    return K.write(CULT, "ready", fr, "loop", "ready, arrow on the string", RANGED, base="archer_ready",
                   extra={"state": "combat (3), ranged"})


def _turn_body(base, tr, hy=None, pitch=None, breath=None):
    """The ready pose turned further side-on along tr = [(frame, 0..1)]: the pelvis 20 deg and the
    shoulders 15 more, the feet planted."""
    ft = feet_of(base)

    def body(k):
        e = float(track(tr, k))
        L = copy_loc(base)
        if hy:
            L[K.HI][0] = K.hips_pos(L) + np.array([0.0, float(track(hy, k)), 0.0])
        rotw(L, "Hips", Y, -20.0 * e)
        K.turn_trunk(L, -15.0 * e, float(track(pitch, k)) if pitch else 0.0)
        if breath:
            rotw(L, "Spine2", X, -float(track(breath, k)))
        plant_feet(L, ft)
        return L
    return body


def shot(var):
    base = P("archer_ready")
    if var == "shoot":
        n, rel = 36, 20
        aim_l, aim_up, pitch = AIM_L, AIM_UP, None
        tr = [(0, 0.0), (8, 1.0), (26, 1.0), (n, 0.0)]
        k_up, k_half, k_full, k_after, k_down = 7, 12, 16, 23, 29
        label = "draws to the jaw, looses (frame 20), back to ready"
    else:
        n, rel = 44, 27
        aim_l, aim_up = HIGH_L, HIGH_UP
        pitch = [(0, 0.0), (10, -6.0), (32, -6.0), (n, 0.0)]
        tr = [(0, 0.0), (10, 1.0), (33, 1.0), (n, 0.0)]
        k_up, k_half, k_full, k_after, k_down = 10, 16, 22, 30, 36
        label = "high arc: bow raised, draws, looses (frame 27), back to ready"
    body = _turn_body(base, tr, hy=[(0, 0.0), (k_full, -0.01), (k_after, -0.01), (n, 0.0)], pitch=pitch,
                      breath=[(0, 0.0), (k_full, 2.0), (rel, 2.5), (k_after, 0.0), (n, 0.0)])
    on_str = along(aim_l, JAW, 0.55)
    half = along(aim_l, JAW, 0.8)
    after = (JAW[0] - 0.06, JAW[1] + 0.01, JAW[2] - 0.12)
    keys = {"L": [(0, None), (k_up, bow(aim_l, aim_up, JAW)), (k_full, bow(aim_l, aim_up, JAW)),
                  (k_after, bow(along(aim_l, (0.12, aim_l[1] - 0.08, aim_l[2]), 1.0), aim_up, JAW)),
                  (k_down, bow(along(READ_L, aim_l, 0.4), READ_UP, READ_R)), (n, None)],
            "R": [(0, None), (k_up, hand(on_str, (-0.40, 1.15, 0.15))), (k_half, hand(half, (-0.45, 1.30, 0.0))),
                  (k_full, hand(JAW, JAW_POLE)), (rel, hand((JAW[0] - 0.01, JAW[1], JAW[2] - 0.01), JAW_POLE)),
                  (k_after, hand(after, JAW_POLE)), (k_down, hand(along(READ_R, after, 0.4))), (n, None)]}
    fr, rep = K.keyed_frames(n, body, keys, base)

    return K.write(CULT, var, fr, "once", label, RANGED, base="archer_ready", release=round(rel / n, 4),
                   events={"full_draw": k_full, "release": rel}, extra={"state": "combat (3), ranged"})


def nock():
    """An arrow from the quiver over the right shoulder: the hand up behind the shoulder, the arrow
    pulled up and out, brought round in front and set on the string, then ready again."""
    base = P("archer_ready")
    n = 40
    body = _turn_body(base, [(0, 0.0), (n, 0.0)], hy=[(0, 0.0), (10, -0.008), (30, -0.004), (n, 0.0)])
    q = (-0.14, 1.60, -0.14)
    qp = (-0.38, 1.30, 0.0)
    keys = {"R": [(0, None), (8, hand(q, qp)), (12, hand((q[0], q[1] - 0.02, q[2] - 0.01), qp)),
                  (18, hand((-0.10, 1.80, -0.06), qp)), (25, hand((0.00, 1.30, 0.24), (-0.38, 1.05, 0.0))),
                  (31, hand(READ_R)), (n, None)],
            "L": [(0, None), (14, bow((0.13, 1.10, 0.40), READ_UP, READ_R)), (28, bow((0.13, 1.10, 0.40), READ_UP, READ_R)),
                  (n, None)]}
    fr, rep = K.keyed_frames(n, body, keys, base)
    return K.write(CULT, "nock", fr, "once", "arrow from the quiver onto the string", RANGED, base="archer_ready",
                   events={"arrow_out": 18, "nocked": 31}, extra={"state": "combat (3), ranged"})


def run():
    carry = P("archer_march")
    fr, move = K.gait("run", carry, stride=1.0, lift=1.0, period=18, hips_dy=-0.02, bounce=0.012, sway=0.010,
                      lean=8.0, twist=3.0, swing=(10.0, 1.0), head=6.0)
    return K.write(CULT, "run", fr, "loop", "run, bow in the hand", RANGED, move=round(move, 3),
                   extra={"state": "combat (3)", "carry_pose": "archer_march"})


# --------------------------------------------------------------------------- melee
def guard(cult=CULT, pose="archer_guard"):
    base = K.load_pose(cult, pose)
    fr = K.breath(base, n=60, bob=0.010, pitch=1.2, sway=0.012, head=3.0, arms=1.2)
    return K.write(cult, "guard", fr, "loop", "melee guard, pugio, crouched", MELEE, base=pose,
                   extra={"state": "combat (3), melee"})


def _off(base, dx, dy, dz, d, pole=(-0.22, -0.18, -0.20)):
    def f(L):
        w = K.offset(L, base, "R", (dx, dy, dz))
        return {"item": DAG, "wrist": w, "dir": gp._n(np.array(d, float)), "pole": w + np.array(pole)}
    return f


def stab(var, cult=CULT, pose="archer_guard"):
    """Melee with the pugio (the archer's and the slinger's)."""
    base = K.load_pose(cult, pose)
    body = strike_body(base, step=0.16, lunge=0.06, yaw=12.0 if var == "thrust" else 16.0, pitch=6.0, wind_yaw=-6.0)
    lh = lambda d: (lambda L: {"kind": "free", "wrist": K.offset(L, base, "L", d),  # noqa: E731
                               "pole": K.offset(L, base, "L", (0.18, -0.16, -0.10))})
    if var == "thrust":    # drawn back at the hip, driven in under the ribs
        keys_r = [(0, None), (7, _off(base, 0.03, -0.03, -0.04, (0.04, 0.15, 1.0))),
                  (K_HIT, _off(base, 0.05, 0.02, 0.38, (0.06, 0.05, 1.0))), (K_HIT + 3, _off(base, 0.05, 0.01, 0.36, (0.06, 0.03, 1.0))),
                  (N_STRIKE, None)]
        label = "pugio driven in under the ribs"
    else:                  # backhand slash across at the neck, from the left shoulder
        keys_r = [(0, None), (7, _off(base, 0.18, 0.18, 0.08, (0.5, 0.7, 0.5), (-0.25, -0.15, -0.15))),
                  (K_HIT, _off(base, 0.02, 0.14, 0.34, (-0.7, 0.2, 0.7))),
                  (K_HIT + 4, _off(base, -0.12, 0.06, 0.28, (-0.8, 0.0, 0.5))), (N_STRIKE, None)]
        label = "backhand slash across at the neck"
    keys = {"R": keys_r,
            "L": [(0, None)] + ([(7, lh((0.10, -0.14, -0.02)))] if var == "slash" else []) +   # 0.53: out of the backswing
                 [(K_HIT, lh((0.06, -0.06, -0.06))), (N_STRIKE - 6, lh((0.0, 0.0, 0.0))), (N_STRIKE, None)]}
    fr, rep = K.keyed_frames(N_STRIKE, body, keys, base, dense=DAG)
    tip = K.ends(G(fr[K_HIT]), DAG)[1]
    print(var, "tip at contact", np.round(tip, 3), flush=True)
    return K.write(cult, var, fr, "strike", label, MELEE, base=pose,
                   release=round(K_HIT / N_STRIKE, 4), events={"contact": K_HIT},
                   extra={"state": "combat (3), melee", "aim_m": [round(float(x), 3) for x in tip]})


def impact(cult=CULT, pose="archer_guard"):
    """Struck: a jolt back onto the right foot, the free left arm flung up, then back into the guard."""
    base = K.load_pose(cult, pose)
    ft = feet_of(base)
    n = 30
    fR1 = K.moved(ft["R"], (0.0, 0.0, -0.12))
    hz = [(0, 0.0), (5, -0.08), (10, -0.10), (22, -0.02), (n, 0.0)]

    def body(k):
        L = copy_loc(base)
        L[K.HI][0] = K.hips_pos(L) + np.array([0.0, float(track([(0, 0.0), (6, 0.01), (14, -0.01), (n, 0.0)], k)),
                                               float(track(hz, k))])
        K.turn_trunk(L, float(track([(0, 0.0), (5, 10.0), (12, 4.0), (n, 0.0)], k)),
                     float(track([(0, 0.0), (4, -7.0), (12, -2.0), (n, 0.0)], k)))
        rotw(L, "Neck", X, float(track([(0, 0.0), (4, -14.0), (12, -4.0), (n, 0.0)], k)))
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
    keys = {"L": [(0, None), (5, lambda L: {"kind": "free", "wrist": K.offset(L, base, "L", (0.08, 0.14, -0.10)),
                                             "pole": K.offset(L, base, "L", (0.25, -0.05, -0.15))}), (16, None), (n, None)],
            "R": [(0, None), (5, _off(base, -0.06, -0.06, -0.08, (-0.2, 0.5, 0.8))), (16, None), (n, None)]}
    fr, rep = K.keyed_frames(n, body, keys, base)
    return K.write(cult, "impact", fr, "once", "struck, jolted back", MELEE, base=pose,
                   extra={"state": "combat (3), melee"}, events={"hit": 2})


def death(cult=CULT, pose="archer_guard"):
    """Hit: he sits down hard and goes over onto his back (death_c), the pugio falling with the arm."""
    keys = {"R": [(0, None), (20, None)], "L": [(0, None), (20, None)]}
    return K.death(cult, pose, MELEE, keys, spec="death_c",
                   label="Death: sits down hard, falls on his back")


ALL = {"poses": make_poses, "relaxed_idle_a": lambda: relaxed_idle("a"), "relaxed_idle_b": lambda: relaxed_idle("b"),
       "relaxed_shout": relaxed_shout, "march_walk": lambda: march("walk"), "march_run": lambda: march("run"),
       "guard": guard, "ready": ready, "shoot": lambda: shot("shoot"), "volley": lambda: shot("volley"),
       "nock": nock, "run": run, "thrust": lambda: stab("thrust"), "slash": lambda: stab("slash"),
       "impact": impact, "death": death}

if __name__ == "__main__":
    names = sys.argv[1:] or list(ALL)
    res = {}
    for nm in names:
        r = ALL[nm]()
        if isinstance(r, dict) and "ok" in r:
            res[nm] = "OK" if r["ok"] else "FAIL: " + "; ".join(r["fails"])
    for k, v in res.items():
        print(f"{k:16s} {v}", flush=True)
