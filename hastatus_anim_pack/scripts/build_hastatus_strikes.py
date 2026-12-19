"""Hastatus strikes in the line (Cascadeur Lite 0.50): variants on reen_guard_k.

  thrust            (0.45, unchanged) the point beside the edge of his board, chest high
  thrust_b          over the rim: the point at the throat, over the top of his board
  thrust_c          round the edge: wider to the right, at the armpit, round his board's edge
  slash_short_a     a short cut down onto his sword shoulder: the blade cocked by the ear, no overhead swing
  slash_short_b     a short flat cut from the right at the head and sword arm, stopped before it
                    crosses our own board
  stab_close        a short stab at close range with no lunge: the weight onto the front foot and the
                    sword shoulder turned in (the stab after the umbo punch)
  thrust_parried    a thrust met by the rim of his board on frame PARRIED and knocked across to our
                    left (the attacker's half of parry_counter)
  bash              (0.42/0.44, unchanged: his rule) the umbo punch

Each starts and ends on reen_guard_k, ~1 s, contact at 0.55 (extras.release and events.contact).
thrust_b/c are the thrust re-aimed (hinge-elbow IK, eased in and out); the short cuts take the
thrust's body and footwork (the lunge step and back) and a right arm keyed by two-bone IK through a
short cut path. Then the pack's passes: props out of the skin, the blade off our own board, the
wrist twist into the forearm, pops eased; then the game check with the neighbour clearance.

    python build_hastatus_strikes.py [--clips thrust_b,thrust_c,slash_short_a,slash_short_b,stab_close,thrust_parried]
"""
import os
import sys
import json
import math
import shutil

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_hastatus_relaxed as R  # noqa: E402
import build_hastatus_draw as D  # noqa: E402
from build_hastatus_relaxed import B, G, LIM, X, Y, Z, gp, poses, copy_loc, slerp  # noqa: E402
from cascadeur_lite import fallfix  # noqa: E402

PACK, CLIPS, PREV, FPS = R.PACK, R.CLIPS, R.PREV, R.FPS
BODY_GLB, SCUTUM_GLB, GLADIUS_GLB = R.BODY_GLB, R.SCUTUM_GLB, D.GLADIUS_GLB
GUARD_GLB = os.path.join(CLIPS, "guard.glb")
FRONTAGE = 0.9
CHEST_Y = 1.25
CONTACT = 16                       # thrust.glb: the point furthest out (0.55 of 30 frames)
ARM_KEY_BONES = D.ARM_KEY_BONES
hermite_quats, arm_to = D.hermite_quats, D.arm_to

_PTS = gp.model_points(GLADIUS_GLB)
XF_G = gp.prop_xf("gladius", _PTS.min(0), _PTS.max(0))
TIP_M = _PTS[np.argmin(_PTS[:, 1])]


def tip_and_dir(g):
    H = g[B.names["RightHand"]] @ XF_G
    tip = (H @ np.append(TIP_M, 1.0))[:3]
    return tip, gp._n(H[:3, :3] @ np.array([0.0, -1.0, 0.0]))


GL = D.GUARD
_gG = G(GL)
R_GUARD = gp._ortho(_gG[B.names["RightHand"]][:3, :3])
D_GUARD = tip_and_dir(_gG)[1]


def hand_for(d, roll):
    """The hand's world rotation that points the blade along d: the guard's grip turned onto d,
    then rolled about the blade."""
    d = gp._n(np.asarray(d, float))
    Ra = gp.quat_mat(gp._arc(D_GUARD, d))
    return gp.quat_mat(gp.q_axis(d, math.radians(roll))) @ Ra @ R_GUARD


def arm_quats(L):
    return [np.asarray(L[B.names[b]][1], float) for b in ARM_KEY_BONES]


def qdev(qa, qb):
    return sum(math.degrees(2 * math.acos(min(1.0, abs(float(gp._n(a) @ gp._n(b)))))) ** 2 for a, b in zip(qa, qb))


_hw = _gG[B.names["RightHand"]][:3, 3]
V_TIP = R_GUARD.T @ (tip_and_dir(_gG)[0] - _hw)          # wrist joint to the point, in the hand's axes
_S0 = _gG[B.names["RightArm"]][:3, 3]
GUARD_OFF = _hw - _S0                                    # the guard's wrist from the shoulder joint


def solve(L, d, prevq, prev, wrist=None, tip=None):
    """Right arm IK: the blade along d (roll about it searched), the wrist at `wrist` or the point
    of the blade at `tip`."""
    pole = G(L)[B.names["RightForeArm"]][:3, 3]
    best = None
    for roll in range(-90, 91, 15):
        Rh = hand_for(d, roll)
        w = wrist if tip is None else np.asarray(tip, float) - Rh @ V_TIP
        for pv in ((prev, None) if prev is not None else (None,)):
            L_, rep = arm_to(L, "R", w, Rh, pole, prev=pv)
            c = sum(v * v for v in rep["over_deg"].values()) + 4.0 * rep["wrist_error_mm"] + 2.0 * qdev(arm_quats(L_), prevq) \
                + 0.02 * roll * roll
            if best is None or c < best[0]:
                best = (c, L_, rep)
    return best[1], best[2]


def dense_path(body, anchors, t_end, every=2):
    """anchors: [(k, kind, value, d)], kind "off" (wrist from the right shoulder joint) or "tip"
    (the point of the blade, world). The guard's own arm at 0 and t_end. Keys every `every` frames
    on the straight path between the anchors (wrist offset eased, blade slerped), so the joint-space
    curve between keys cannot swing the blade wide."""
    A = [(0, GUARD_OFF, D_GUARD, None)]
    for k, kind, val, d in anchors:
        d = gp._n(np.asarray(d, float))
        if kind in ("tip", "cut"):                         # "cut": the point at contact, no held reach
            sh = G(body[k])[B.names["RightArm"]][:3, 3]
            if len(val) == 3 and val is not None and not isinstance(val, np.ndarray):
                val = target_of(G(body[0])[B.names["Hips"]][:3, 3], val)
            off = np.asarray(val, float) - hand_for(d, 0) @ V_TIP - sh
            A.append((k, off, d, np.asarray(val, float)) if kind == "tip" else (k, off, d, None))
        elif kind == "w":                                  # the wrist in the world, x/z from the start hips
            h0 = G(body[0])[B.names["Hips"]][:3, 3]
            sh = G(body[k])[B.names["RightArm"]][:3, 3]
            A.append((k, target_of(h0, val) - sh, d, None))
        else:
            A.append((k, np.asarray(val, float), d, None))
    A.append((t_end, GUARD_OFF, D_GUARD, None))
    # a reach held over three frames, the point on the same line: the wrist cannot flip at contact
    extra = []
    for k, off, d, tip in A:
        if tip is not None:
            for dk, back in ((-1, 0.07), (1, 0.05)):
                extra.append((k + dk, off - back * d, d, tip - back * d))
    A = sorted(A + extra, key=lambda a: a[0])
    keys = []
    for (k0, o0, d0, _), (k1, o1, d1, t1) in zip(A, A[1:]):
        for k in range(k0 + every, k1 + 1, every):
            if k >= t_end:
                break
            if k1 - k < every and k != k1:
                continue
            w = D.smooth((k - k0) / float(k1 - k0))
            dk = gp._n((1 - w) * d0 + w * d1)
            keys.append((k, (1 - w) * o0 + w * o1, dk, t1 if k == k1 else None))
        if k1 < t_end and all(kk != k1 for kk, *_ in keys):
            keys.append((k1, o1, d1, t1))
    return sorted(keys, key=lambda t: t[0])


def key_arm(body, anchors, t_end):
    solved, worst, tips = {}, 0.0, {}
    prevq, prev = arm_quats(body[0]), None
    for k, off, d, tip in dense_path(body, anchors, t_end):
        L = body[k]
        sh = G(L)[B.names["RightArm"]][:3, 3]
        near = (k - max(solved) <= 3) if solved else False
        Lk, rep = solve(L, d, prevq, prev if near else None, wrist=sh + off, tip=tip)
        prev = (rep["forearm_twist_deg"], rep["upper_arm_roll_deg"])
        worst = max(worst, rep["wrist_error_mm"])
        prevq = arm_quats(Lk)
        solved[k] = prevq
        if tip is not None:
            tips[k] = float(np.linalg.norm(tip_and_dir(G(Lk))[0] - tip))
    ks = sorted(solved)
    times = [0] + ks + [t_end]
    kq = [arm_quats(body[0])] + [solved[k] for k in ks] + [arm_quats(body[-1])]
    out = []
    for k, L0 in enumerate(body):
        L = copy_loc(L0)
        for j, bn in enumerate(ARM_KEY_BONES):
            qs = [q[j] for q in kq]
            for i in range(1, len(qs)):
                if float(qs[i] @ qs[i - 1]) < 0:
                    qs[i] = -qs[i]
            L[B.names[bn]][1] = list(hermite_quats(times, qs, float(min(k, t_end))))
        out.append(L)
    return out, worst, tips


def target_of(h0, rel):
    return np.array([h0[0] + rel[0], rel[1], h0[2] + rel[2]])


COCK = (8, "off", (-0.02, -0.40, -0.06), (0.0, 0.2, 0.98))     # the point back by the hip, forward


def thrust_anchors(body, rel):
    h0 = G(body[0])[B.names["Hips"]][:3, 3]
    tgt = target_of(h0, rel)
    sh = G(body[CONTACT])[B.names["RightArm"]][:3, 3]
    d = gp._n(tgt - sh)
    # 0.53: from over the rim the fist came home across our own board (thumb in the rim at f21),
    # so a high thrust comes back wide of it, on the sword side
    wide = -0.07 if rel[1] > 1.4 else 0.0
    # 0.53: at close range (no lunge, hips forward over the front foot) the point cocked by the hip
    # went into the right thigh at f7; it is drawn back higher and wider there
    # the high thrust too: its tired versions (hips lower, slower wind-up) put the point in the thigh
    cock = ((8, "off", (-0.06, -0.30, -0.06), (0.0, 0.2, 0.98)) if rel[2] < 1.2 else
            (8, "off", (-0.06, -0.36, -0.06), (0.0, 0.2, 0.98)) if rel[1] > 1.4 else COCK)
    return [cock, (12, "off", (0.0, -0.30, 0.18), d), (CONTACT, "tip", tgt, d),
            (19, "off", (wide, -0.24, 0.34), d), (22, "off", (wide, -0.36, 0.12), (0.0, 0.1, 1.0))], tgt


def guard_body(n=31):
    """The guard with a short weight shift onto the front foot and the sword shoulder turned in:
    the body for a stab at close range (no lunge step)."""
    import build_hastatus_charge as C
    gG = R.feet_of(GL)
    out = []
    for k in range(n):
        L = copy_loc(GL)
        b = R.bump(k, 4, n - 4)
        L[C.HI][0] = C.hips_pos(GL) + np.array([0.0, -0.04 * b, 0.14 * b])
        C.turn_trunk(L, 10.0 * b, 6.0 * b)
        R.plant_feet(L, {"L": gG["L"], "R": gG["R"]})
        out.append(L)
    out[0], out[-1] = copy_loc(GL), copy_loc(GL)
    return out


def parried_anchors(body, rel):
    """A thrust met by the rim of his board at PARRIED: the blade knocked across to our left."""
    h0 = G(body[0])[B.names["Hips"]][:3, 3]
    tgt = target_of(h0, rel)
    sh = G(body[PARRIED])[B.names["RightArm"]][:3, 3]
    d = gp._n(tgt - sh)
    off = target_of(h0, (rel[0] + 0.22, rel[1] + 0.10, rel[2] - 0.06))   # 0.53: was +0.28, the fist then dragged over our rim
    d2 = gp._n(off - G(body[18])[B.names["RightArm"]][:3, 3])
    return [COCK, (11, "off", (0.0, -0.30, 0.18), d), (PARRIED, "cut", tgt, d),
            (18, "cut", off, d2), (22, "off", (-0.06, -0.30, 0.16), (0.1, 0.1, 1.0))], tgt   # 0.53: home wide of our rim


PARRIED = 14
THRUSTS = {
    "thrust_b": ("Thrust over the rim, at the throat", (-0.10, 1.47, 1.52)),
    "thrust_c": ("Thrust round the edge of his board, at the armpit", (-0.20, 1.24, 1.45)),
    "stab_close": ("Short stab at close range, no lunge (after the umbo punch)", (-0.15, 1.22, 1.14)),
    "thrust_parried": ("Thrust knocked aside by the rim of his board", (-0.10, 1.26, 1.29)),
}
CUTS = {
    # positions: x/z from the start hips, y from the floor ("w" the wrist, "tip" the point at contact)
    # a short cut down onto his sword shoulder: cocked by the ear (not over the head), down and across
    "slash_short_a": [(8, "w", (-0.30, 1.30, 0.28), (-0.10, 0.90, -0.40)),
                      (12, "w", (-0.22, 1.32, 0.58), (-0.05, 0.75, 0.66)),
                      (CONTACT, "cut", (0.08, 1.25, 1.40), (0.16, -0.10, 0.98)),
                      (19, "w", (0.03, 1.22, 1.16), (0.16, -0.36, 0.92)),
                      (23, "w", (-0.08, 1.10, 0.70), (0.0, -0.20, 0.98))],
    # a short flat cut from the right at his head and sword arm: the blade cocked back by the right
    # ear, never out to the side, and stopped before it crosses our own board
    "slash_short_b": [(8, "w", (-0.24, 1.22, 0.28), (-0.12, 0.55, -0.83)),
                      (12, "w", (-0.22, 1.24, 0.56), (-0.20, 0.25, 0.95)),
                      (CONTACT, "tip", (0.0, 1.30, 1.45), (0.35, 0.05, 0.94)),
                      (19, "w", (0.04, 1.16, 0.86), (0.60, 0.0, 0.80))],
}
LABELS = {"slash_short_a": "Short cut down at the sword shoulder", "slash_short_b": "Short flat cut from the right"}

_CLEAR = None


def guard_clear():
    global _CLEAR
    if _CLEAR is None:
        acc = gp.check_clip(GUARD_GLB, BODY_GLB, "loop", props={"gladius": GLADIUS_GLB, "scutum": SCUTUM_GLB}, step=5,
                            accept={"frontage": FRONTAGE})
        _CLEAR = (acc["lateral_m"]["left"], acc["lateral_m"]["right"])
    return _CLEAR


def passes(glb, n, rep):
    ends = {0, n - 1}
    props = {"gladius": GLADIUS_GLB, "scutum": SCUTUM_GLB}
    rep["props_cleared"] = fallfix.clear_props(glb, B, props, keep=ends, max_deg=45)
    rep["twist"] = gp.twist_to_forearm(glb, B, keep=ends)
    hold = ends | {CONTACT}               # the point stays where it was aimed
    rep["depop"] = [fallfix.depop_glb(glb, B, keep=hold)]
    for _ in range(3):
        c = fallfix.clear_props(glb, B, props, keep=ends, max_deg=45)
        b = fallfix.clear_board(glb, B, GLADIUS_GLB, SCUTUM_GLB, keep=ends)
        rep.setdefault("board_cleared", []).append(b)
        if not (c.get("gladius") or c.get("scutum") or b["frames"]):
            break
        rep["depop"].append(fallfix.depop_glb(glb, B, keep=hold))


def finish(name, glb, label, extra):
    c = gp.Clip(glb, B)
    n = c.n_frames
    seconds = (n - 1) / FPS
    rel = round(CONTACT / (n - 1), 4)
    g = B.globals(c, CONTACT / FPS)
    tip, d = tip_and_dir(g)
    ex = {"base_pose": "reen_guard_k", "events": {"contact": {"frame": CONTACT, "time_s": round(CONTACT / FPS, 4)}},
          "props": {"gladius": "RightHand", "scutum": "LeftHand"}, "frontage_m": FRONTAGE,
          "tip_at_contact": [round(float(v), 3) for v in tip], "blade_dir_at_contact": [round(float(v), 3) for v in d]}
    ex.update(extra)
    gp.set_meta(glb, glb, name, seconds, True, move=0.0, release=rel, label=label, extra=ex)
    acc = gp.check_clip(glb, BODY_GLB, "strike", props={"gladius": GLADIUS_GLB, "scutum": SCUTUM_GLB},
                        guard_glb=GUARD_GLB, step=1, accept={"frontage": FRONTAGE, "clear": guard_clear()})
    print("ACCEPT:", name, "OK" if acc["ok"] else "FAIL", acc["fails"], "tip", ex["tip_at_contact"], flush=True)
    failed = glb[:-4] + ".FAILED.glb"
    if os.path.exists(failed):
        os.remove(failed)
    if not acc["ok"]:
        os.replace(glb, failed)
    with open(os.path.join(PREV, f"{name}_check.json"), "w", encoding="utf-8") as fh:
        json.dump({"summary": {"clip": os.path.basename(glb if acc["ok"] else failed), "seconds": seconds,
                               "extras": ex, "accept": acc}}, fh, indent=1, default=str)
    return acc


def build(name):
    out = os.path.join(CLIPS, f"{name}.glb")
    rep = {}
    src = "guard" if name == "stab_close" else ("thrust" if name in THRUSTS else "slash")
    body = guard_body() if src == "guard" else R._clip_locals(os.path.join(CLIPS, f"{src}.glb"))[0]
    n = len(body)
    extra = {"from": f"{src}'s body and step (0.45), the sword arm keyed by two-bone IK on a straight path"}
    if name in THRUSTS:
        label, rel = THRUSTS[name]
        anchors, tgt = (parried_anchors if name == "thrust_parried" else thrust_anchors)(body, rel)
        extra["aimed_at"] = [round(float(v), 3) for v in tgt]
    elif name in CUTS:
        label, anchors = LABELS[name], CUTS[name]
    else:
        raise SystemExit(f"unknown clip {name}")
    fr, err, tips = key_arm(body, anchors, n - 6)
    fr[0], fr[-1] = copy_loc(body[0]), copy_loc(body[-1])
    gp.write_clip(R.TEMPLATE, out, fr, B, name=name)
    passes(out, n, rep)
    extra.update({"ik_wrist_error_mm": round(err, 1), "ik_tip_error_mm": {k: round(1000 * v, 1) for k, v in tips.items()}})
    return finish(name, out, label, extra)


ALL = ["thrust_b", "thrust_c", "slash_short_a", "slash_short_b", "stab_close", "thrust_parried"]

if __name__ == "__main__":
    argv = sys.argv[1:]
    want = argv[argv.index("--clips") + 1].split(",") if "--clips" in argv else ALL
    res = {nm: build(nm) for nm in want}
    print("SUMMARY:", json.dumps({k: {"ok": v["ok"], "lint": v["lint_proxy"]["warnings"], "fails": v["fails"],
                                      "lat": v.get("lateral_m"), "board": v.get("gladius_scutum_gap_mm")}
                                  for k, v in res.items()}))
