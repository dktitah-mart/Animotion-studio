"""0.16: joining clips at the closest pose (no Blender needed).

The idea comes from motion matching (UE's GASP picks, every few frames, the frame in its
whole library whose pose and velocities are closest to where the character is now). For
baked combos the same search runs once, offline: where clip A ends and clip B starts, find
the frame pair (one near the end of A, one near the start of B) where the two poses and
their velocities are most alike, join there, and fade the small remaining difference out
over a few frames. A foot that stands at the join stays on its spot until it lifts.

    best = match(a, b)                    # {"exit": frame in a, "entry": frame in b, "cost"}
    combo, info = stitch(a, b, blend=6)   # one doc, keyed on every frame
    combo, info = chain([a, b, c])

Poses are compared in each body's own space (the hips' ground point, facing -Y), so a clip
recorded somewhere else or facing another way still matches; B is then moved and turned so
its hips land where A's hips are at the join.
"""
import copy
import math

import numpy as np

from . import animjson as aj
from . import contacts as cc
from .footlock import FEET, dense_doc, heading, masks_to_contacts, qmul, qyaw, rz, smooth

# how much each point counts in the pose distance (hands carry the weapon and the shield)
WEIGHTS = {"hips": 1.0, "chest": 1.0, "head": 0.5, "hand_L": 1.0, "hand_R": 1.5,
           "foot_L": 1.0, "foot_R": 1.0}
VEL_WEIGHT = 0.15    # (m/s) of velocity difference counts as this many metres of position


def _frame_of(dense, i):
    f = heading(dense, i)
    yaw = math.atan2(f[1], f[0]) - math.atan2(-1.0, 0.0)    # turn that takes -Y to f
    h = dense["p"]["hips"][i]
    return np.array([h[0], h[1], 0.0]), yaw


def features(dense, names=None):
    """(F, n) pose + velocity features in the body's own space. names: the points to use
    (0.30: two clips are compared on the points both have)."""
    frames = dense["frames"]
    F = len(frames)
    names = [n for n in (names or WEIGHTS) if n in dense["p"]]
    fps = 1.0 / max(1e-6, float(frames[1] - frames[0])) if F > 1 else 1.0
    pos = np.zeros((F, len(names), 3))
    for i in range(F):
        o, yaw = _frame_of(dense, i)
        R = rz(-yaw)
        for j, n in enumerate(names):
            pos[i, j] = R @ (dense["p"][n][i] - o)
    vel = np.zeros_like(pos)
    if F > 1:
        vel[1:-1] = (pos[2:] - pos[:-2]) * 0.5
        vel[0], vel[-1] = pos[1] - pos[0], pos[-1] - pos[-2]
    # hips speed in its own space (a body moving forward must join one moving forward)
    hv = np.zeros((F, 3))
    for i in range(F):
        a, b = max(0, i - 1), min(F - 1, i + 1)
        _, yaw = _frame_of(dense, i)
        d = dense["p"]["hips"][b] - dense["p"]["hips"][a]
        hv[i] = rz(-yaw) @ d / max(1, b - a)
    w = np.sqrt(np.array([WEIGHTS[n] for n in names]))[None, :, None]
    fv = np.concatenate([(pos * w).reshape(F, -1),
                         (vel * w * VEL_WEIGHT * 30.0).reshape(F, -1),
                         hv * VEL_WEIGHT * 30.0 * 1.5], axis=1)
    return fv, names


def match(a, b, exit_window=None, entry_window=None):
    """The closest pair of frames: exit in a, entry in b. Windows are (first, last) frames;
    default: the last 40% of a, the first 40% of b (a strike's guard and wind-up)."""
    da, db = aj.evaluate(a), aj.evaluate(b)
    fa, fb = da["frames"], db["frames"]
    if exit_window is None:
        exit_window = (fa[0] + 0.6 * (fa[-1] - fa[0]), fa[-1])
    if entry_window is None:
        entry_window = (fb[0], fb[0] + 0.4 * (fb[-1] - fb[0]))
    common = [n for n in WEIGHTS if n in da["p"] and n in db["p"]]
    Fa, _ = features(da, common)
    Fb, _ = features(db, common)
    ia = [i for i, f in enumerate(fa) if exit_window[0] <= f <= exit_window[1]]
    ib = [i for i, f in enumerate(fb) if entry_window[0] <= f <= entry_window[1]]
    if not ia or not ib:
        raise ValueError("empty search window")
    D = ((Fa[ia][:, None, :] - Fb[ib][None, :, :]) ** 2).sum(axis=2)
    k = int(np.argmin(D))
    i, j = ia[k // len(ib)], ib[k % len(ib)]
    n = len(WEIGHTS)
    return {"exit": int(fa[i]), "entry": int(fb[j]), "cost": round(float(math.sqrt(D.flat[k] / n)), 4),
            "_i": i, "_j": j, "_da": da, "_db": db}


def _rot_vec(R, v):
    return [round(float(x), 5) for x in R @ np.asarray(v, float)]


def stitch(a, b, blend=6, exit_frame=None, entry_frame=None, exit_window=None,
           entry_window=None, step_tol=0.12, step_frames=8):
    """Join b onto a at the closest pose. Returns (doc, info). A foot standing at the join
    more than step_tol m from where b puts it steps there over step_frames frames."""
    m = match(a, b, exit_window, entry_window)
    da, db = m["_da"], m["_db"]
    i, j = m["_i"], m["_j"]
    if exit_frame is not None:
        i = int(np.argmin(np.abs(da["frames"] - exit_frame)))
    if entry_frame is not None:
        j = int(np.argmin(np.abs(db["frames"] - entry_frame)))
    oa, ya = _frame_of(da, i)
    ob, yb = _frame_of(db, j)
    dyaw = ya - yb
    R = rz(dyaw)
    qy = qyaw(dyaw)
    t = oa - R @ ob

    fa0 = int(da["frames"][0])
    seam = int(da["frames"][i])
    tail = list(range(j + 1, len(db["frames"])))
    F = (i + 1) + len(tail)
    frames = np.arange(fa0, fa0 + F, dtype=float)
    out = {"frames": frames, "p": {}, "q": {}, "pole": {}}

    def b_pos(arr, k):
        return R @ arr[k] + t

    mb = aj.contact_masks(b, db["frames"])
    busy, steps, step_air = [1], [], {}
    for name, A in da["p"].items():
        if name not in db["p"]:
            continue
        B = db["p"][name]
        v = np.zeros((F, 3))
        v[:i + 1] = A[:i + 1]
        off = A[i] - b_pos(B, j)
        fade = np.array([1.0 - smooth((k + 1) / (blend + 1)) for k in range(len(tail))])
        lift = np.zeros(len(tail))
        if name in FEET and name in mb and mb[name][j]:
            # a foot standing at the join keeps the whole offset until it lifts, then fades
            # it out over its swing (it never slides on the floor)
            ivs = [iv for iv in cc.intervals(mb[name]) if iv[0] <= j <= iv[1]]
            end = ivs[0][1] if ivs else j
            nxt = [iv[0] for iv in cc.intervals(mb[name]) if iv[0] > end]
            land = nxt[0] if nxt else end + blend
            fh = float(np.hypot(off[0], off[1]))
            if fh > step_tol and end - j > step_frames + 2:
                # too far from where b wants it (a lunge stance into a guard): the foot
                # steps there right after the join, one foot at a time
                s0 = busy[0]
                for k in range(len(tail)):
                    u = (k - s0) / float(step_frames)
                    fade[k] = 1.0 if u <= 0 else (0.0 if u >= 1 else 1.0 - smooth(u))
                    if 0 < u < 1:
                        lift[k] = min(0.08, 0.25 * fh) * math.sin(math.pi * u)
                        step_air.setdefault(name, []).append(i + 1 + k)
                busy[0] = s0 + step_frames + 1
                steps.append({"foot": name, "frames": [seam + 1 + s0, seam + 1 + s0 + step_frames],
                              "length_m": round(fh, 3)})
            else:
                for k, src in enumerate(tail):
                    if src <= end:
                        fade[k] = 1.0
                    elif src < land:
                        fade[k] = 1.0 - smooth((src - end) / max(1, land - end))
                    else:
                        fade[k] = 0.0
        for k, src in enumerate(tail):
            v[i + 1 + k] = b_pos(B, src) + off * fade[k] + np.array([0.0, 0.0, lift[k]])
        out["p"][name] = v
    for name, A in da["pole"].items():
        if name not in db["pole"]:
            continue
        B = db["pole"][name]
        v = np.zeros((F, 3))
        v[:i + 1] = A[:i + 1]
        off = A[i] - b_pos(B, j)
        for k, src in enumerate(tail):
            v[i + 1 + k] = b_pos(B, src) + off * (1.0 - smooth((k + 1) / (blend + 1)))
        out["pole"][name] = v
    for name, A in da["q"].items():
        if name not in db["q"]:
            continue
        B = db["q"][name]
        v = np.zeros((F, 4))
        v[:i + 1] = A[:i + 1]
        qb = qmul(qy, B[j])
        if np.dot(qb, A[i]) < 0:
            qb = -qb
        dq = qmul(A[i], qb * np.array([1, -1, -1, -1]))       # A = dq * B at the join
        for k, src in enumerate(tail):
            s = 1.0 - smooth((k + 1) / (blend + 1))
            d = aj._slerp(np.array([1.0, 0, 0, 0]), dq, s)
            v[i + 1 + k] = qmul(d, qmul(qy, B[src]))
        out["q"][name] = v

    # contacts, events, labels, orient carried over (b's frames moved to the new timeline)
    shiftb = seam - int(db["frames"][j])
    ma = aj.contact_masks(a, da["frames"])
    masks = {}
    for e in set(ma) | set(mb):
        mk = np.zeros(F, bool)
        if e in ma:
            mk[:i + 1] = ma[e][:i + 1]
        if e in mb:
            for k, src in enumerate(tail):
                mk[i + 1 + k] = mb[e][src]
        for k in step_air.get(e, []):
            mk[k] = False
        masks[e] = mk
    labels = {int(k["frame"]): k.get("label") for k in a["keys"]
              if k.get("label") and k["frame"] <= seam}
    labels.update({int(k["frame"]) + shiftb: k.get("label") for k in b["keys"]
                   if k.get("label") and k["frame"] > db["frames"][j]})
    labels[seam] = "join"
    orient = {}

    def _b_orient(src):
        o = aj.orient_at(b, int(db["frames"][src]))
        if o:
            o = copy.deepcopy(o)
            for r in o.values():
                for fld in ("fwd", "up"):
                    if r.get(fld) is not None:
                        r[fld] = _rot_vec(R, r[fld])
        return o or {}

    has_b = any(k.get("orient") for k in b["keys"])
    b0 = _b_orient(tail[0]) if has_b and len(tail) else {}
    if any(k.get("orient") for k in a["keys"]) or b0:
        for f in range(fa0, seam + 1):
            o = aj.orient_at(a, f) or {}
            # 0.30: a role only b turns (a strike's hand after an idle) holds b's first
            # turn through a, so it does not snap on at the join
            for role, r in b0.items():
                o.setdefault(role, copy.deepcopy(r))
            if o:
                orient[f] = o
    if has_b:
        oS = orient.get(seam, {})
        for k, src in enumerate(tail):
            o = _b_orient(src)
            if o and k < blend:       # 0.30: turn over the blend frames, not in one
                s_ = smooth((k + 1) / (blend + 1))
                for role, r in o.items():
                    ra = oS.get(role)
                    if not ra:
                        continue
                    for fld in ("fwd", "up"):
                        if r.get(fld) is not None and ra.get(fld) is not None:
                            v = (1 - s_) * np.asarray(ra[fld], float) + s_ * np.asarray(r[fld], float)
                            n = float(np.linalg.norm(v))
                            if n > 1e-6:
                                r[fld] = [round(float(x), 4) for x in v / n]
            if o:
                orient[seam + 1 + k] = o
    doc = dense_doc(a, out, labels, orient)
    doc["name"] = f"{a.get('name', 'a')}+{b.get('name', 'b')}"
    doc["contacts"] = masks_to_contacts(frames, masks)
    ev = [e for e in a.get("events", []) if e["frame"] <= seam]
    for e in b.get("events", []):
        if e["frame"] > db["frames"][j]:
            e2 = copy.deepcopy(e)
            e2["frame"] = int(e["frame"]) + shiftb
            ev.append(e2)
    doc["events"] = ev
    doc.pop("phases", None)
    doc["note"] = (f"stitched: {a.get('name', 'a')} to frame {seam}, then "
                   f"{b.get('name', 'b')} from frame {int(db['frames'][j]) + 1}")
    jump = {n: round(float(np.linalg.norm(out["p"][n][i] - b_pos(db["p"][n], j))), 4)
            for n in out["p"]}
    info = {"exit": seam, "entry": int(db["frames"][j]), "cost": m["cost"],
            "b_shift_frames": shiftb, "pose_gap_m": jump,
            "turn_deg": round(math.degrees(dyaw), 1), "frames": [fa0, fa0 + F - 1],
            "steps": steps}
    return doc, info


def chain(docs, blend=6):
    out, infos = docs[0], []
    for d in docs[1:]:
        out, info = stitch(out, d, blend)
        infos.append(info)
    return out, infos
