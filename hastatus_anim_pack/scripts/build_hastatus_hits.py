"""Hastatus hit reactions by place and force (Cascadeur Lite 0.50), on reen_guard_k.

  hit_shield_light   the board knocked: shield arm driven in, a half-step of weight back
  hit_shield_heavy   the board battered: shield arm driven in, sword arm flung, two steps back
  hit_helmet_light   head snapped back and turned, knees give a little
  hit_helmet_heavy   head and trunk thrown back, knees dip, a step back to catch himself
  hit_torso_light    doubles over the belly, the board drops
  hit_torso_heavy    folds over, knees buckle, a step back, comes up
  hit_leg_light      the right knee buckles, weight drops onto it, he leans to the hurt side
  hit_leg_heavy      the right knee nearly to the ground, the board down to prop himself, up again

Each starts on reen_guard_k and ends on it (the heavy ones a step or two back: extras.move_end).
The hit lands on frame HIT (events.hit) so the attacker's contact can be synced to it. Every reaction
is shaped to read from the RTS camera: the part hit moves first and furthest.

    python build_hastatus_hits.py [--clips hit_shield_light,...]
"""
import os
import sys
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_hastatus_relaxed as R  # noqa: E402
import build_hastatus_charge as C  # noqa: E402
from build_hastatus_relaxed import B, X, Y, Z, copy_loc, blend, plant_feet, feet_of  # noqa: E402

smooth, track, turn_trunk, shifted, moved, stepping = C.smooth, C.track, C.turn_trunk, C.shifted, C.moved, C.stepping
GUARD, HI, FPS = C.GUARD, C.HI, C.FPS
HIT = 4

# keys: [(frame, value)]; hips (dx, dy, dz); trunk pitch (+ forward), yaw (+ to his left), roll (+ head to his right)
SPEC = {
    "hit_shield_light": dict(
        n=24, back=0.0, label="Takes a light blow on the shield",
        hip=[(0, (0, 0, 0)), (HIT, (0, -0.01, 0.01)), (7, (0, -0.04, -0.05)), (12, (0, -0.03, -0.03)), (18, (0, 0, 0))],
        pitch=[(0, 0), (HIT, 3), (7, -5), (12, 1), (18, 0)], yaw=[(0, 0), (7, -5), (16, 0)],
        bumps=[("LeftShoulder", Y, 12.0, HIT - 1, 13), ("LeftArm", Y, 8.0, HIT - 1, 12), ("Neck", X, -6.0, HIT, 12)]),
    "hit_shield_heavy": dict(
        n=40, back=0.30, label="Takes a heavy blow on the shield, driven back",
        hip=[(0, (0, 0, 0)), (HIT, (0, -0.01, 0.01)), (8, (0, -0.06, -0.12)), (14, (0, -0.07, -0.24)),
             (22, (0, -0.04, -0.30)), (30, (0, 0, -0.30))],
        pitch=[(0, 0), (HIT, 3), (8, -12), (14, -6), (22, 3), (30, 0)], yaw=[(0, 0), (8, -8), (16, -4), (28, 0)],
        stepsR=[(6, 12, (0.0, -0.18)), (16, 22, (0.0, -0.12))], stepsL=[(11, 17, (0.0, -0.30))],
        bumps=[("LeftShoulder", Y, 14.0, HIT - 1, 20), ("LeftArm", X, -6.0, HIT - 1, 18),
               ("RightShoulder", Y, -5.0, HIT, 20), ("RightArm", X, 10.0, HIT, 18), ("Neck", X, -10.0, HIT, 16)]),
    "hit_helmet_light": dict(
        n=26, back=0.0, label="Takes a light blow on the helmet",
        hip=[(0, (0, 0, 0)), (HIT, (0, 0, 0)), (7, (0, -0.04, -0.03)), (13, (0, -0.02, -0.01)), (20, (0, 0, 0))],
        pitch=[(0, 0), (HIT, 0), (7, -6), (13, 2), (20, 0)], yaw=[(0, 0), (HIT, 0), (7, 6), (16, 0)],
        bumps=[("Neck", X, -22.0, HIT - 1, 14), ("Head_d", X, -12.0, HIT - 1, 12), ("Neck", Y, 14.0, HIT - 1, 14),
               ("LeftShoulder", Y, 6.0, HIT, 12)]),
    "hit_helmet_heavy": dict(
        n=44, back=0.18, label="Takes a heavy blow on the helmet, staggers",
        hip=[(0, (0, 0, 0)), (HIT, (0, 0, 0)), (8, (0, -0.08, -0.08)), (14, (0, -0.12, -0.16)),
             (22, (0, -0.08, -0.18)), (32, (0, 0, -0.18))],
        pitch=[(0, 0), (HIT, 0), (8, -14), (14, 4), (22, 6), (32, 0)], yaw=[(0, 0), (HIT, 0), (8, -7), (16, -3), (30, 0)],
        stepsR=[(8, 15, (0.0, -0.18))], stepsL=[(15, 22, (0.0, -0.18))],
        bumps=[("Neck", X, -30.0, HIT - 1, 18), ("Head_d", X, -16.0, HIT - 1, 16), ("Neck", Y, -20.0, HIT - 1, 18),
               ("LeftShoulder", Y, 12.0, HIT, 22), ("RightShoulder", Y, -8.0, HIT, 22)]),
    "hit_torso_light": dict(
        n=26, back=0.0, label="Takes a light blow to the body",
        hip=[(0, (0, 0, 0)), (HIT, (0, 0, 0)), (7, (0, -0.04, -0.06)), (13, (0, -0.03, -0.03)), (20, (0, 0, 0))],
        pitch=[(0, 0), (HIT, 0), (7, 13), (13, 7), (20, 0)], yaw=[(0, 0), (7, -4), (16, 0)],
        bumps=[("LeftShoulder", Y, -8.0, HIT, 14), ("Neck", X, 8.0, HIT, 14)], board_drop=(HIT, 16, 0.0)),   # 0.53: a dropped board put its rim in the thigh
    "hit_torso_heavy": dict(
        n=44, back=0.20, label="Takes a heavy blow to the body, folds over",
        hip=[(0, (0, 0, 0)), (HIT, (0, 0, 0)), (8, (0, -0.10, -0.12)), (14, (0, -0.14, -0.18)),
             (22, (0, -0.10, -0.20)), (32, (0, 0, -0.20))],
        pitch=[(0, 0), (HIT, 0), (8, 20), (14, 24), (22, 12), (32, 0)], yaw=[(0, 0), (8, -6), (20, -2), (30, 0)],
        stepsR=[(7, 14, (0.0, -0.20))], stepsL=[(18, 25, (0.0, -0.20))],
        bumps=[("LeftShoulder", Y, -12.0, HIT, 24), ("RightShoulder", Y, 8.0, HIT, 24), ("Neck", X, 12.0, HIT, 22)],
        board_drop=(HIT, 26, -10.0)),
    "hit_leg_light": dict(
        n=28, back=0.0, label="Takes a light blow to the leg",
        hip=[(0, (0, 0, 0)), (HIT, (0, 0, 0)), (8, (-0.03, -0.08, -0.02)), (14, (-0.02, -0.05, -0.01)), (22, (0, 0, 0))],
        pitch=[(0, 0), (HIT, 0), (8, 8), (14, 4), (22, 0)], roll=[(0, 0), (HIT, 0), (8, 6), (14, 3), (22, 0)],
        yaw=[(0, 0), (8, 4), (18, 0)],
        bumps=[("Neck", X, 10.0, HIT, 16), ("LeftShoulder", Y, -6.0, HIT, 16)]),
    "hit_leg_heavy": dict(
        n=52, back=0.0, label="Takes a heavy blow to the leg, nearly falls",
        hip=[(0, (0, 0, 0)), (HIT, (0, 0, 0)), (9, (-0.04, -0.22, -0.04)), (16, (-0.05, -0.30, -0.06)),
             (26, (-0.04, -0.26, -0.05)), (36, (-0.01, -0.08, -0.01)), (44, (0, 0, 0))],
        pitch=[(0, 0), (HIT, 0), (9, 12), (16, 16), (26, 12), (36, 4), (44, 0)],
        roll=[(0, 0), (HIT, 0), (9, 8), (16, 10), (28, 6), (40, 0)], yaw=[(0, 0), (12, 6), (36, 0)],
        bumps=[("Neck", X, 12.0, HIT, 40), ("LeftShoulder", Y, -14.0, HIT, 40), ("LeftArm", Y, -8.0, HIT, 40)],
        board_drop=(HIT, 40, -10.0)),
}


def kick(k, k0, k1, rise=3):
    """0 outside [k0, k1]: up fast to 1 in `rise` frames (the blow), then eased back down."""
    kp = k0 + rise
    if k <= k0 or k >= k1:
        return 0.0
    if k <= kp:
        return smooth((k - k0) / float(rise))
    return 1.0 - smooth((k - kp) / float(k1 - kp))


def roll_trunk(L, roll):
    for bn, w in (("Spine", 0.4), ("Spine1", 0.3), ("Spine2", 0.3)):
        R.rotw(L, bn, Z, w * roll)


def frames(sp):
    n, back = sp["n"], sp["back"]
    gG = feet_of(GUARD)
    Gs = shifted(GUARD, (0.0, 0.0, -back))
    body = []
    for k in range(n):
        L = copy_loc(GUARD)
        L[HI][0] = C.hips_pos(GUARD) + track(sp["hip"], k)
        turn_trunk(L, float(track(sp.get("yaw", [(0, 0)]), k)), float(track(sp.get("pitch", [(0, 0)]), k)))
        if "roll" in sp:
            roll_trunk(L, float(track(sp["roll"], k)))
        for bn, ax, deg, k0, k1 in sp.get("bumps", []):
            b = kick(k, k0, k1)
            if b > 1e-4:
                R.rotw(L, bn, ax, deg * b)
        if "board_drop" in sp:                         # the shield arm sags: the board drops and opens
            k0, k1, deg = sp["board_drop"]
            b = kick(k, k0, k1, rise=4)
            if b > 1e-4:
                R.rotw(L, "LeftArm", X, deg * b)
        FL = stepping(gG["L"], sp.get("stepsL", []), k)
        FR = stepping(gG["R"], sp.get("stepsR", []), k)
        plant_feet(L, {"L": FL, "R": FR})
        body.append(L)
    for k in range(n - 6, n):
        w = smooth((k - (n - 6)) / 5.0)
        L = blend(body[k], Gs, w)
        plant_feet(L, {"L": moved(gG["L"], (0, 0, -back)), "R": moved(gG["R"], (0, 0, -back))})
        body[k] = L
    body[0] = copy_loc(GUARD)
    body[-1] = copy_loc(Gs)
    return body, [0.0, 0.0, -back]


def build(name):
    sp = SPEC[name]
    fr, me = frames(sp)
    place, force = name.split("_")[1:3]
    ex = {"hit_place": place, "force": force, "state": "3b combat, hit reaction"}
    if sp["back"]:
        ex["move_end"] = me
    return C.finish(name, fr, "once", {"start": "reen_guard_k", "end": "reen_guard_k"}, sp["label"],
                    {"hit": HIT, "guard": len(fr) - 1}, ex)


ALL = list(SPEC)

if __name__ == "__main__":
    argv = sys.argv[1:]
    want = argv[argv.index("--clips") + 1].split(",") if "--clips" in argv else ALL
    res = {nm: build(nm) for nm in want}
    print("SUMMARY:", json.dumps({k: {"ok": v["ok"], "lint": v["lint_proxy"]["warnings"], "fails": v["fails"]}
                                  for k, v in res.items()}))
