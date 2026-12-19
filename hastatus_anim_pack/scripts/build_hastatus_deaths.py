"""Hastatus deaths, two more beside `death` (Cascadeur Lite 0.50), from reen_guard_k, under 3 s.

  death     (0.44, unchanged) a heavy hit from the front, the knees go, he falls on his back
  death_b   run through the belly: folds over the blow, the knees give, he pitches forward onto his face
  death_c   struck on the helmet: the knees go at once, he sits down hard, then falls back

Built in numpy on body.glb: a collapse with the feet planted (two-bone leg IK), then the whole body
turns about the point it falls over (knees for death_b, the seat for death_c), the arms going slack,
and every frame is put on the floor (nothing under it, and from the first touch nothing above it
either: a falling man is always on the ground somewhere). Then fallfix.fix_fall: joint limits, the
sword arm out of the body, the board flat. Both fall along the file (forward or back), so the body
stays out of the neighbour's place.

    python build_hastatus_deaths.py [--clips death_b,death_c]
"""
import os
import sys
import json
import math

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_hastatus_relaxed as R  # noqa: E402
import build_hastatus_charge as C  # noqa: E402
import build_hastatus_hits as H  # noqa: E402
from build_hastatus_relaxed import B, G, LIM, X, Y, Z, gp, poses, copy_loc, blend, plant_feet, feet_of  # noqa: E402
from cascadeur_lite import fallfix  # noqa: E402

smooth, track, turn_trunk = C.smooth, C.track, C.turn_trunk
GUARD, HI, FPS, CLIPS = C.GUARD, C.HI, C.FPS, C.CLIPS
HIT = 4
FLOOR = gp.FLOOR
# A dead man lies where he falls: he may reach up to the neighbour's file line (0.9 m), never past it.
# (The 0.44 `death` reaches 1.1 m with the sword arm thrown out to the right.)
DEAD_CLEAR = (0.87, 0.87)

SPEC = {
    "death_b": dict(
        n=66, label="Death: run through, pitches forward onto his face", place="torso",
        # collapse: hips down and back over bent knees, folding over the belly
        hip=[(0, (0, 0, 0)), (HIT, (0, 0, 0)), (9, (0, -0.10, -0.08)), (16, (0, -0.30, -0.10)), (22, (0, -0.40, -0.06))],
        pitch=[(0, 0), (HIT, 0), (9, 24), (16, 36), (22, 40)], yaw=[(0, 0), (12, -6), (22, -4)],
        bumps=[("Neck", X, 14.0, HIT, 30), ("LeftShoulder", Y, -10.0, HIT, 30)],
        k_fall=22, k_land=40, axis=X, angle=78.0, pivot="knees",
        slack={"RightArm": (X, -22.0), "LeftArm": (X, -20.0), "Neck": (X, -20.0)}),
    "death_c": dict(
        n=70, label="Death: struck on the helmet, sits down hard, falls back", place="helmet",
        hip=[(0, (0, 0, 0)), (HIT, (0, 0, 0)), (8, (0, -0.16, -0.06)), (14, (0, -0.42, -0.14)), (19, (0, -0.52, -0.18))],
        pitch=[(0, 0), (HIT, 0), (8, -12), (14, 8), (19, 14)], yaw=[(0, 0), (8, -10), (19, -6)],
        bumps=[("Neck", X, -30.0, HIT - 1, 14), ("Neck", Y, -18.0, HIT - 1, 16), ("Head_d", X, -12.0, HIT - 1, 12)],
        k_fall=20, k_land=36, axis=X, angle=-80.0, pivot="seat",
        feet_fwd=[(0, 0.0), (8, 0.02), (14, 0.16), (19, 0.24)],
        slack={"RightArm": (Z, 20.0), "LeftArm": (Z, -20.0), "Neck": (X, 12.0)}),
}


def rot(axis, deg):
    return gp.quat_mat(gp.q_axis(np.asarray(axis, float), math.radians(deg)))


def collapse(sp):
    gG = feet_of(GUARD)
    out = []
    for k in range(sp["k_fall"] + 1):
        L = copy_loc(GUARD)
        L[HI][0] = C.hips_pos(GUARD) + track(sp["hip"], k)
        turn_trunk(L, float(track(sp["yaw"], k)), float(track(sp["pitch"], k)))
        for bn, ax, deg, k0, k1 in sp["bumps"]:
            b = H.kick(k, k0, k1)
            if b > 1e-4:
                R.rotw(L, bn, ax, deg * b)
        tg = {}
        for sd in ("L", "R"):          # 0.55 (fix list 5): death_c's feet slide out as he sits down
            T = gG[sd].copy()
            T[:3, 3] += np.array([0.0, 0.0, float(track(sp.get("feet_fwd", [(0, 0.0)]), k))])
            tg[sd] = T
        plant_feet(L, tg)
        poses.hinge_legs(B, LIM, L, margin=2.0)      # 0.55: knees as hinges, inside the table
        out.append(L)
    return out


def pivot_of(sp, L):
    g = G(L)
    if sp["pivot"] == "knees":
        kn = 0.5 * (g[B.names["LeftLeg"]][:3, 3] + g[B.names["RightLeg"]][:3, 3])
        return np.array([kn[0], FLOOR, kn[2] + 0.05])
    hp = g[HI][:3, 3]
    return np.array([hp[0], FLOOR, hp[2] - 0.05])


def topple(sp, LA):
    n, k0, k1 = sp["n"], sp["k_fall"], sp["k_land"]
    P = pivot_of(sp, LA)
    hp0 = np.asarray(LA[HI][0], float)
    q0 = gp._n(np.asarray(LA[HI][1], float))
    out = []
    for k in range(k0 + 1, n):
        t = min(1.0, (k - k0) / float(k1 - k0))
        a = t * t                                           # falls faster and faster
        if k > k1:                                          # the bounce on landing, dying away
            u = (k - k1) / 6.0
            a = 1.0 - 0.05 * math.sin(math.pi * min(u, 1.0)) * math.exp(-0.5 * u)
        Rm = rot(sp["axis"], sp["angle"] * a)
        L = copy_loc(LA)
        L[HI][0] = list(P + Rm @ (hp0 - P))
        L[HI][1] = list(gp.mat_quat(Rm @ gp.quat_mat(q0)))
        s = smooth(min(1.0, (k - k0) / float(k1 - k0 + 6)))
        for bn, (ax, deg) in sp["slack"].items():
            R.rotw(L, bn, ax, deg * s)
        out.append(L)
    return out


def floor_fit(frames, k_touch, props):
    """Every frame on the floor: lifted out of it always, and from k_touch put down onto it too."""
    sub = np.arange(0, len(B.dominant), 3)
    mask = np.zeros(len(B.dominant), bool)
    mask[sub] = True
    PR = {}
    for it, m in props.items():
        pts = gp.model_points(m)
        PR[it] = (gp.prop_xf(it, pts.min(0), pts.max(0)), pts[::max(1, len(pts) // 300)])
    dys = []
    for k, L in enumerate(frames):
        g = G(L)
        low = float(B.skin(g, mask=mask)[:, 1].min())
        for it, (xf, pts) in PR.items():
            M = g[B.names[gp.ITEMS[it]["socket"]]] @ xf
            low = min(low, float((pts @ M[:3, :3].T + M[:3, 3])[:, 1].min()))
        dy = FLOOR + 0.002 - low                      # 2 mm over: the fit uses every third vertex
        dys.append(dy if k >= k_touch else max(0.0, dy))
    dys = np.array(dys)
    sm = dys.copy()                                       # a light ease so the fit does not jitter
    for k in range(k_touch, len(dys)):
        lo, hi = max(k_touch, k - 2), min(len(dys), k + 3)
        sm[k] = dys[lo:hi].mean()
    sm = np.maximum(sm, np.where(np.arange(len(dys)) >= 0, dys, 0.0))   # never under the floor
    for k, L in enumerate(frames):
        if abs(sm[k]) > 1e-6:
            hp = np.asarray(L[HI][0], float)
            hp[1] += sm[k]
            L[HI][0] = list(hp)
    return {"lift_mm": [round(1000 * float(v), 1) for v in sm[::6]]}


def build(name):
    sp = SPEC[name]
    props = {"gladius": C.GLADIUS_GLB, "scutum": C.SCUTUM_GLB}
    A = collapse(sp)
    fr = A + topple(sp, A[-1])
    fr[0] = copy_loc(GUARD)
    rep = {"floor": floor_fit(fr, sp["k_fall"], props)}
    out = os.path.join(CLIPS, f"{name}.glb")
    gp.write_clip(R.TEMPLATE, out, fr, B, name=name)
    rep["fall_fix"] = fallfix.fix_fall(out, B, ("roman", "reen_guard_k"), props)
    # 0.55 (fix list 5): the fix's swings and clamps left sudden speed changes (left shoulder f17,
    # left elbow f26-27 in death_c); eased, the first frame (the guard) kept
    rep["deaccel"] = fallfix.deaccel_glb(out, B, DEACCEL_BONES, thresh=12.0, keep=(0,))
    c = gp.Clip(out, B)                                   # fix_fall may move arms: the floor again
    fr2 = [B.locals_at(c, k / FPS) for k in range(c.n_frames)]
    rep["floor2"] = floor_fit(fr2, sp["k_fall"], props)
    fr2[0] = copy_loc(GUARD)
    acc = C.finish(name, fr2, "death", {"start": "reen_guard_k", "end": None}, sp["label"],
                   {"hit": HIT, "fall": sp["k_fall"], "ground": sp["k_land"]},
                   {"hit_place": sp["place"], "state": "3b combat, death", "build": {k: str(v)[:400] for k, v in rep.items()}},
                   accept={"clear": DEAD_CLEAR})
    return acc


DEACCEL_BONES = ["LeftArm", "LeftForeArm_d", "LeftHand_d", "RightArm", "RightForeArm", "RightHand_d", "Spine",
                 "Spine1", "Spine2", "Neck", "Head_d", "LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg", "LeftFoot", "RightFoot"]
ALL = list(SPEC)

if __name__ == "__main__":
    argv = sys.argv[1:]
    want = argv[argv.index("--clips") + 1].split(",") if "--clips" in argv else ALL
    res = {nm: build(nm) for nm in want}
    print("SUMMARY:", json.dumps({k: {"ok": v["ok"], "lint": v["lint_proxy"]["warnings"], "fails": v["fails"]}
                                  for k, v in res.items()}))
