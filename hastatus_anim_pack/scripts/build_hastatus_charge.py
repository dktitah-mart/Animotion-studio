"""Hastatus charge contact, paired (Cascadeur Lite 0.49, state 3b).

  charge_impact_att        from `combat_run_k` (the run at charge speed, root motion baked): the
                           last stride lands the left foot wide and braced, the scutum hits (event
                           `contact`), the body crashes over the front leg, the right foot comes
                           up into the guard stance; ends on reen_guard_k, moved forward
                           (extras.move_end).
  charge_impact_def        from reen_guard_k: braces (leans into the board), takes the hit (event
                           `contact`), the trunk is thrown back and he gives ground one short step
                           (right foot, then left); ends on reen_guard_k, 18 cm back.
  charge_impact_def_heavy  the same hit, too strong: the board is knocked aside, he staggers back
                           two steps with each foot, catches himself and comes back to the guard,
                           55 cm back.
  shield_push              loop: both feet planted, low and leaning into the board, heaving.

Pairs: sync_meta files beside the clips (charge_impact_sync.json, charge_impact_heavy_sync.json,
shield_push_sync.json) give where the other man stands (offset, yaw 180), on which attacker frame
the defender's clip starts, and the contact frames. Played so, the boards touch at `contact` and
never pass through each other (cascadeur_lite.paired); each clip also plays alone.

The feet never slide: a planted foot is held by a leg IK, a foot that moves steps (lifted, landing
flat). Clips that end displaced give the displacement in extras.move_end (metres, body space
[x, 0, z]); the game moves the soldier by it when the clip ends. Every clip passes the neighbour
clearance check (frontage 0.9 m): it takes no more room sideways than the guard itself.

    python build_hastatus_charge.py [--clips charge_impact_att,charge_impact_def,...]
"""
import os
import sys
import json
import functools
import math

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_hastatus_relaxed as R  # noqa: E402
import build_hastatus_draw as D  # noqa: E402
from build_hastatus_relaxed import B, G, X, Y, Z, gp, poses, copy_loc, blend, plant_feet, feet_of, slerp  # noqa: E402
from cascadeur_lite import paired  # noqa: E402

PACK, CLIPS, PREV, FPS = R.PACK, R.CLIPS, R.PREV, R.FPS
BODY_GLB, SCUTUM_GLB, GLADIUS_GLB = R.BODY_GLB, R.SCUTUM_GLB, D.GLADIUS_GLB
FRONTAGE = 0.9
smooth, step = D.smooth, D.step
HI = B.names["Hips"]
LEG_SET = (B.descendants("LeftUpLeg") | B.descendants("RightUpLeg")) & set(B.names)
LEG_BONES = sorted(LEG_SET)
UPPER_BONES = sorted(n for n in B.names if n != "Hips" and n not in LEG_SET)
GUARD = D.GUARD


def track(keys, k):
    if k <= keys[0][0]:
        return np.asarray(keys[0][1], float)
    for (k0, v0), (k1, v1) in zip(keys, keys[1:]):
        if k <= k1:
            w = smooth((k - k0) / max(1e-9, k1 - k0))
            return (1 - w) * np.asarray(v0, float) + w * np.asarray(v1, float)
    return np.asarray(keys[-1][1], float)


def turn_trunk(L, yaw, pitch):
    for bn, w in (("Spine", 0.3), ("Spine1", 0.35), ("Spine2", 0.35)):
        if abs(yaw) > 1e-6:
            R.rotw(L, bn, Y, w * yaw)
        if abs(pitch) > 1e-6:
            R.rotw(L, bn, X, w * pitch)


def shifted(L, d):
    out = copy_loc(L)
    out[HI][0] = np.asarray(out[HI][0], float) + np.asarray(d, float)
    return out


def moved(T, d):
    M = T.copy()
    M[:3, 3] = M[:3, 3] + np.asarray(d, float)
    return M


def hips_pos(L):
    return np.asarray(L[HI][0], float).copy()


def stepping(F0, steps, k, lift=0.06):
    """A foot that takes `steps` [(k0, k1, (dx, dz))] one after another from F0 (4x4)."""
    T = F0
    for k0, k1, (dx, dz) in steps:
        T1 = moved(T, (dx, 0.0, dz))
        if k <= k0:
            return T
        if k < k1:
            return step(T, T1, (k - k0) / float(k1 - k0), lift=lift)
        T = T1
    return T


# --------------------------------------------------------------------------- the run in
@functools.lru_cache(maxsize=1)
def run_src():
    """S1 (0.59): the run loop, read on first use: (frames, frame count without the repeat, metres per
    frame the planted foot glides back)."""
    run, _ = R._clip_locals(os.path.join(CLIPS, "run.glb"))
    return run, len(run) - 1, R.foot_speed(run[:-1]) / FPS


def __getattr__(name):           # the old module-level RUN, RUN_N, V_RUN (PEP 562)
    if name in ("RUN", "RUN_N", "V_RUN"):
        return run_src()[("RUN", "RUN_N", "V_RUN").index(name)]
    raise AttributeError(name)


def save_run_pose():
    P = poses.from_clip(B, os.path.join(CLIPS, "run.glb"), 0, name="combat_run_k", role="charge_start",
                        state="combat (3), running",
                        source={"from": "run.glb frame 0 (combat run, gladius in hand, left foot just planted)"},
                        props={"gladius": "RightHand", "scutum": "LeftHand"},
                        notes=["Start of charge_impact_att (0.49): the attacker's clip starts on this frame of the run."])
    poses.save(P, "roman")
    return P


def run_root(k):
    """Run frame k with its root motion put back: the hips go forward, a planted foot stays put."""
    RUN, RUN_N, V_RUN = run_src()
    L = copy_loc(RUN[k % RUN_N])
    L[HI][0] = np.asarray(L[HI][0], float) + np.array([0.0, 0.0, V_RUN * k])
    return L


# --------------------------------------------------------------------------- attacker
ATT_N, K_PLANT = 42, 18
K_CONTACT = K_PLANT + 3          # the plant, then the body's weight drives the board in


def att_frames():
    RUN, RUN_N, V_RUN = run_src()
    gG = feet_of(GUARD)
    runP = run_root(K_PLANT)
    fP = feet_of(runP)
    # the braced plant: the left foot lands where the stride would put it, but wide and turned as
    # in the guard; the whole guard stance is built round it
    S = np.array([0.0, 0.0, fP["L"][2, 3] - gG["L"][2, 3]])
    FL = moved(gG["L"], S)
    RF = moved(gG["R"], S)
    Gs = shifted(GUARD, S)
    hG = hips_pos(Gs)
    hP = hips_pos(runP)
    pitch = [(0, 0.0), (8, 0.0), (16, 10.0), (K_PLANT, 12.0), (21, 19.0), (25, 11.0), (34, 0.0)]
    y_pre = [(0, 0.0), (10, 0.0), (17, -0.035)]
    body = []
    for k in range(ATT_N):
        base = run_root(min(k, K_PLANT))
        wU = smooth((k - 6) / 10.0)
        wL = smooth((k - (K_PLANT + 1)) / 10.0)
        L = blend(base, Gs, wU, UPPER_BONES)
        L = blend(L, Gs, wL, LEG_BONES)
        L[HI][1] = slerp(base[HI][1], Gs[HI][1], smooth((k - 10) / 14.0))
        if k <= K_PLANT:
            h = hips_pos(base) + np.array([0.0, float(track(y_pre, k)), 0.0])
        else:
            # crash over the front leg: the run's speed dies in 6 frames (a cubic from the plant's
            # speed to rest, a little past the guard's spot), then settles back
            s = min(1.0, (k - K_PLANT) / 6.0)
            z0, z1, m0 = hP[2], hG[2] + 0.045, V_RUN * 6.0
            zz = (2 * s ** 3 - 3 * s ** 2 + 1) * z0 + (s ** 3 - 2 * s ** 2 + s) * m0 + (-2 * s ** 3 + 3 * s ** 2) * z1
            zz += (hG[2] - (hG[2] + 0.045)) * smooth((k - (K_PLANT + 6)) / 10.0)
            yy = track([(K_PLANT, hP[1] - 0.035), (22, hG[1] - 0.06), (35, hG[1])], k)
            xx = track([(K_PLANT, hP[0]), (30, hG[0])], k)
            h = np.array([xx, yy, zz])
        L[HI][0] = h
        turn_trunk(L, 0.0, float(track(pitch, k)))
        # the board takes the blow: the shield shoulder gives a little, the sword shoulder drives on
        b = R.bump(k, K_PLANT - 1, K_PLANT + 9)
        if b > 1e-4:
            R.rotw(L, "LeftShoulder", Y, 6.0 * b)
            R.rotw(L, "Neck", X, -6.0 * b)
            R.rotw(L, "LeftArm", X, -7.0 * b)    # 0.53: the board's rim was in the front shin at f21
        if k >= 10:
            if k <= K_PLANT:
                w = smooth((k - 10) / float(K_PLANT - 10))
                fr = feet_of(base)
                TL = fr["L"].copy()
                TL[:3, 3] = TL[:3, 3] + w * (FL[:3, 3] - fP["L"][:3, 3])
                TL[:3, :3] = gp.quat_mat(slerp(gp.mat_quat(gp._ortho(fr["L"][:3, :3])), gp.mat_quat(gp._ortho(FL[:3, :3])), w))
                TR = fr["R"]
            else:
                TL = FL
                TR = step(fP["R"], RF, (k - K_PLANT) / 9.0, lift=0.03) if k < K_PLANT + 9 else RF
            plant_feet(L, {"L": TL, "R": TR})
        body.append(L)
    # the last frames come to the guard exactly
    for k in range(ATT_N - 7, ATT_N):
        w = smooth((k - (ATT_N - 7)) / 6.0)
        L = blend(body[k], Gs, w)
        plant_feet(L, {"L": FL, "R": RF})
        body[k] = L
    body[0] = copy_loc(RUN[0])
    body[-1] = copy_loc(Gs)
    return body, [float(S[0]), 0.0, float(S[2])]


# --------------------------------------------------------------------------- defender
K_HIT = 6


def def_frames(heavy):
    gG = feet_of(GUARD)
    if not heavy:
        n, back = 34, 0.18
        hip = [(0, (0, 0, 0)), (5, (0, -0.03, 0.02)), (K_HIT, (0, -0.035, 0.02)), (9, (0, -0.05, -0.08)),
               (14, (0, -0.05, -0.15)), (20, (0, -0.03, -0.19)), (28, (0, 0, -back)), (n - 1, (0, 0, -back))]
        pitch = [(0, 0.0), (5, 7.0), (K_HIT, 8.0), (8, -4.0), (12, -2.0), (20, 4.0), (28, 0.0)]
        yaw = [(0, 0.0), (n - 1, 0.0)]
        stepsR = [(7, 13, (0.0, -back))]
        stepsL = [(12, 19, (0.0, -back))]
        sh, arm, rsh, until = 8.0, 0.0, 0.0, 16
    else:
        n, back = 48, 0.55
        hip = [(0, (0, 0, 0)), (5, (0, -0.03, 0.02)), (K_HIT, (0, -0.035, 0.02)), (10, (0, -0.06, -0.18)),
               (16, (0, -0.07, -0.36)), (23, (0, -0.05, -0.50)), (31, (0, -0.02, -0.56)), (40, (0, 0, -back)),
               (n - 1, (0, 0, -back))]
        pitch = [(0, 0.0), (5, 7.0), (K_HIT, 8.0), (9, -14.0), (14, -8.0), (20, -2.0), (28, 6.0), (36, 2.0), (42, 0.0)]
        yaw = [(0, 0.0), (K_HIT, 0.0), (9, -8.0), (16, -5.0), (26, 3.0), (36, 0.0)]
        stepsR = [(7, 12, (0.0, -0.30)), (18, 24, (0.0, -0.25))]
        stepsL = [(12, 18, (0.0, -0.38)), (24, 30, (0.0, -0.17))]
        sh, arm, rsh, until = 14.0, 0.0, -8.0, 22
    Gs = shifted(GUARD, (0.0, 0.0, -back))
    body = []
    for k in range(n):
        L = copy_loc(GUARD)
        L[HI][0] = hips_pos(GUARD) + track(hip, k)
        turn_trunk(L, float(track(yaw, k)), float(track(pitch, k)))
        brace = smooth(k / float(K_HIT)) * (1.0 - smooth((k - K_HIT) / 3.0))
        if brace > 1e-4:
            R.rotw(L, "LeftShoulder", Y, -5.0 * brace)
        b = R.bump(k, K_HIT - 1, until)
        if b > 1e-4:
            R.rotw(L, "LeftShoulder", Y, sh * b)
            if arm:
                R.rotw(L, "LeftArm", Y, arm * b)
            if rsh:
                R.rotw(L, "RightShoulder", Y, rsh * b)
            R.rotw(L, "Neck", X, -5.0 * b)
        plant_feet(L, {"L": stepping(gG["L"], stepsL, k), "R": stepping(gG["R"], stepsR, k)})
        body.append(L)
    for k in range(n - 6, n):
        w = smooth((k - (n - 6)) / 5.0)
        L = blend(body[k], Gs, w)
        plant_feet(L, {"L": moved(gG["L"], (0, 0, -back)), "R": moved(gG["R"], (0, 0, -back))})
        body[k] = L
    body[0] = copy_loc(GUARD)
    body[-1] = copy_loc(Gs)
    return body, [0.0, 0.0, -back]


# --------------------------------------------------------------------------- push
PUSH_P = 40


def push_frames():
    gG = feet_of(GUARD)
    body = []
    for k in range(PUSH_P + 1):
        ph = 2 * math.pi * k / PUSH_P
        s, s2 = math.sin(ph), math.sin(2 * ph)
        L = copy_loc(GUARD)
        L[HI][0] = hips_pos(GUARD) + np.array([0.0, -0.06 - 0.012 * s, 0.07 + 0.025 * s + 0.004 * s2])
        turn_trunk(L, 2.0 * s, 15.0 + 3.0 * s)
        R.rotw(L, "LeftShoulder", Y, -8.0 - 3.0 * s)
        R.rotw(L, "Neck", X, -10.0 - 2.0 * s)
        plant_feet(L, {"L": gG["L"], "R": gG["R"]})
        body.append(L)
    body[-1] = copy_loc(body[0])
    P = poses.new("shield_push_k", "roman", role="shield_push", state="combat (3b), pressing shield to shield",
                  source={"from": "reen_guard_k: hips 7 cm forward and 6 cm down, trunk 15 deg forward, shield shoulder in"},
                  props={"gladius": "RightHand", "scutum": "LeftHand"},
                  notes=["First and last frame of the shield_push loop (0.49)."])
    P["bones"] = poses.from_locals(B, body[0])
    poses.save(P, "roman")
    return body


# --------------------------------------------------------------------------- export and checks
_CLEAR = None


def guard_clear():
    """How far the guard itself reaches to either side of the file line (skin, gladius, scutum)."""
    global _CLEAR
    if _CLEAR is None:
        acc = gp.check_clip(os.path.join(CLIPS, "guard.glb"), BODY_GLB, "loop",
                            props={"gladius": GLADIUS_GLB, "scutum": SCUTUM_GLB}, step=5, accept={"frontage": FRONTAGE})
        _CLEAR = (acc["lateral_m"]["left"], acc["lateral_m"]["right"])
    return _CLEAR


def finish(name, frames, kind, base_pose, label, events, extra, accept=None):
    out = os.path.join(CLIPS, f"{name}.glb")
    failed = out[:-4] + ".FAILED.glb"
    for p in (out, failed):
        if os.path.exists(p):
            os.remove(p)
    n = len(frames)
    seconds = (n - 1) / FPS
    gp.write_clip(R.TEMPLATE, out, frames, B, name=name)
    ev = {k: {"frame": int(v), "time_s": round(v / FPS, 4)} for k, v in events.items()}
    ex = {"base_pose": base_pose, "events": ev, "state": "3b charge contact",
          "props": {"gladius": "RightHand", "scutum": "LeftHand"}, "frontage_m": FRONTAGE}
    ex.update(extra or {})
    gp.set_meta(out, out, name, seconds, kind != "loop", move=0.0, label=label, extra=ex)
    acc_in = {"frontage": FRONTAGE, "clear": guard_clear()}
    acc_in.update(accept or {})
    acc = gp.check_clip(out, BODY_GLB, kind, props={"gladius": GLADIUS_GLB, "scutum": SCUTUM_GLB}, step=1,
                        accept=acc_in)
    print("ACCEPT:", name, "OK" if acc["ok"] else "FAIL", acc["fails"], flush=True)
    if not acc["ok"]:
        os.replace(out, failed)
    with open(os.path.join(PREV, f"{name}_check.json"), "w", encoding="utf-8") as fh:
        json.dump({"summary": {"clip": os.path.basename(out if acc["ok"] else failed), "seconds": seconds,
                               "events": ev, "extras": ex, "accept": acc}}, fh, indent=1, default=str)
    return acc


PAIRS = {"charge_impact": ("charge_impact_att", "charge_impact_def", K_CONTACT, K_HIT),
         "charge_impact_heavy": ("charge_impact_att", "charge_impact_def_heavy", K_CONTACT, K_HIT),
         "shield_push": ("shield_push", "shield_push", 0, PUSH_P // 2)}


def pair(nm):
    a, d, ka, kd = PAIRS[nm]
    ga, gd = os.path.join(CLIPS, f"{a}.glb"), os.path.join(CLIPS, f"{d}.glb")
    if not (os.path.exists(ga) and os.path.exists(gd)):
        return {"ok": False, "fails": ["a clip of the pair failed its own check"]}
    sync, rep = paired.fit_pair(ga, gd, BODY_GLB, SCUTUM_GLB, ka, kd, frontage=FRONTAGE,
                                loop=(a == d == "shield_push"))
    sync.update({"pair": nm, "attacker": f"male/{a}", "defender": f"male/{d}",
                 "events": {"contact": {"attacker_frame": ka, "defender_frame": kd}},
                 "notes": ["Start the defender's clip on attacker frame defender_start_frame (negative: before the "
                           "attacker's starts; for the loop, a phase offset). Put him at victim_offset_m, turned "
                           "victim_yaw_deg, in the attacker's space at the attacker's first frame.",
                           "Across the line the boards line up when the defender stands that far to the attacker's "
                           "left: in a line that is the enemy file that faces the attacker's board."]})
    path = os.path.join(CLIPS, f"{nm}_sync.json")
    for p in (path, path[:-5] + ".FAILED.json"):
        if os.path.exists(p):
            os.remove(p)
    with open(path if rep["ok"] else path[:-5] + ".FAILED.json", "w", encoding="utf-8") as fh:
        json.dump(sync, fh, indent=1)
    with open(os.path.join(PREV, f"{nm}_pair_check.json"), "w", encoding="utf-8") as fh:
        json.dump({"sync": sync, "check": rep}, fh, indent=1)
    print("PAIR:", nm, "OK" if rep["ok"] else "FAIL", rep["fails"], "offset", rep["offset_m"],
          "min gap", rep["board_gap_min_m"], "at", rep["board_gap_min_frame"], flush=True)
    return rep


def build(name):
    V_RUN = run_src()[2]
    if name == "charge_impact_att":
        save_run_pose()
        fr, me = att_frames()
        return finish(name, fr, "once", {"start": "combat_run_k", "end": "reen_guard_k"}, "Charge into the enemy's shields",
                      {"plant": K_PLANT, "contact": K_CONTACT, "guard": len(fr) - 1},
                      {"move_end": me, "root_motion": "baked: the run-in moves the hips forward at the run's speed "
                                                      f"({V_RUN * FPS:.2f} m/s); extras.move is 0, move_end is where he stands at the end",
                       "pair": ["charge_impact_sync.json", "charge_impact_heavy_sync.json"]},
                      accept={"float_tol": None})
    if name in ("charge_impact_def", "charge_impact_def_heavy"):
        heavy = name.endswith("heavy")
        fr, me = def_frames(heavy)
        return finish(name, fr, "once", {"start": "reen_guard_k", "end": "reen_guard_k"},
                      "Knocked back by a charge" if heavy else "Takes a charge on the shield",
                      {"contact": K_HIT, "guard": len(fr) - 1},
                      {"move_end": me, "pair": "charge_impact_heavy_sync.json" if heavy else "charge_impact_sync.json"})
    if name == "shield_push":
        fr = push_frames()
        return finish(name, fr, "loop", "shield_push_k", "Shield to shield, pushing", {},
                      {"pair": "shield_push_sync.json"})
    raise SystemExit(f"unknown clip {name}")


ALL = ["charge_impact_att", "charge_impact_def", "charge_impact_def_heavy", "shield_push"]

if __name__ == "__main__":
    argv = sys.argv[1:]
    want = argv[argv.index("--clips") + 1].split(",") if "--clips" in argv else ALL
    res = {nm: build(nm) for nm in want}
    pairs = argv[argv.index("--pairs") + 1].split(",") if "--pairs" in argv else list(PAIRS)
    pr = {nm: pair(nm) for nm in pairs if nm}
    print("SUMMARY:", json.dumps({**{k: {"ok": v["ok"], "lint": v["lint_proxy"]["warnings"], "fails": v["fails"],
                                        "lateral": v.get("lateral_m")} for k, v in res.items()},
                                  **{k: {"ok": v["ok"], "fails": v["fails"], "min_gap": v.get("board_gap_min_m")}
                                     for k, v in pr.items()}}))
