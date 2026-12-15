"""0.16: one strike, many distances and angles (no Blender needed).

The idea comes from motion warping in UE's Game Animation Sample (GASP): one recorded
motion is bent at runtime so it ends where the game needs it. For baked clips the same
warp runs offline, many times: one thrust becomes a thrust at 0.9, 1.1, 1.3 m, straight
ahead and 30 degrees to either side, each its own clip to bake.

warp(doc, distance=1.3, angle_deg=-30) moves the strike so the striking point (the impact
event's point, hand_R for the gladius) reaches a target `distance` metres (horizontal) from
where the hips stand at the start, turned `angle_deg` (+ is to the character's left). The
change grows smoothly from the start of the wind-up to the impact frame and then holds:
  - the body (hips, chest, head, hands, the elbow and knee poles, hips/chest rotation and
    the wrist/head orient) moves and turns with it,
  - a foot only changes place while it is in the air: a standing foot stays where it
    stands, a stepping foot lands where the warp wants it (a longer or shorter lunge),
  - then a reach pass (core/footlock) lowers the hips where the rear leg is too short for
    the longer lunge. Beyond about +-0.35 m the lunge looks stretched: the report says so.

variants(doc, distances, angles) returns {name: doc} for every pair.
"""
import copy
import math

import numpy as np

from . import animjson as aj
from . import contacts as cc
from .footlock import (FEET, apply_drop, dense_doc, leg_length, masks_to_contacts, qmul, qyaw,
                       reach_drop, rz, smooth)

STRETCH = 0.35       # m of extra (or less) lunge beyond which the report warns


def _impact(doc):
    for e in doc.get("events") or []:
        if e.get("type") == "impact":
            return int(e["frame"]), e.get("point", "hand_R")
    c = (doc.get("phases") or {}).get("contact")
    if c is not None:
        return int(c), "hand_R"
    raise ValueError("no impact event or contact phase: give frame= and point=")


def _start(doc):
    ph = doc.get("phases") or {}
    a = ph.get("anticipation")
    if a:
        return int(a[0])
    return int(aj.frame_range(doc)[0])


def warp(doc, distance=None, angle_deg=0.0, height=None, frame=None, point=None, start=None,
         reach=True, slack=0.08, step_frames=8):
    """Returns (doc, report). distance None keeps the strike's own distance. When the body
    moves more than `slack` m, a foot that would stand through the whole strike steps in
    (or back) over step_frames frames at the start of the wind-up."""
    C, pt = _impact(doc) if frame is None or point is None else (int(frame), point)
    if frame is not None:
        C = int(frame)
    if point is not None:
        pt = point
    S = _start(doc) if start is None else int(start)
    dense = aj.evaluate(doc)
    frames = dense["frames"]
    F = len(frames)
    iC = int(np.argmin(np.abs(frames - C)))
    iS = int(np.argmin(np.abs(frames - S)))
    hips0 = dense["p"]["hips"][iS]
    pivot = np.array([hips0[0], hips0[1], 0.0])
    hand = dense["p"][pt][iC]
    rel = hand - pivot
    d0 = float(np.hypot(rel[0], rel[1]))
    dist = d0 if distance is None else float(distance)
    th = math.radians(angle_deg)
    R = rz(th)
    rel_new = R @ rel
    if d0 > 1e-6:
        rel_new[:2] *= dist / d0
    if height is not None:
        rel_new[2] = float(height)
    # rotate about the pivot by th, then move by delta, both scaled by s(t)
    delta = rel_new - R @ rel
    s = np.array([0.0 if f <= S else (1.0 if f >= C else smooth((f - S) / max(1, C - S)))
                  for f in frames])

    def body(v, k):
        Rk = rz(th * s[k])
        return Rk @ (v - pivot) + pivot + delta * s[k]

    out = {"frames": frames, "p": {}, "q": {}, "pole": {}}
    masks = aj.contact_masks(doc, frames)
    foot_w = {}
    for e in FEET:
        if e not in dense["p"]:
            continue
        m = masks.get(e, np.zeros(F, bool))
        w = np.zeros(F)        # how much of the warp the foot carries, frame by frame
        ivs = cc.intervals(m)
        # a standing foot carries what the warp was at the frame it landed; in the air it
        # goes from what it carried at lift-off to what it will carry when it lands
        held = 0.0
        last_end = -1
        for a, b in ivs:
            w[a:b + 1] = s[a] if a > 0 else 0.0
            if a == 0:
                w[a:b + 1] = 0.0
            # the swing before this contact
            if last_end >= 0 and a - last_end > 1:
                for k in range(last_end + 1, a):
                    u = (k - last_end) / float(a - last_end)
                    w[k] = held + (w[a] - held) * smooth(u)
            held = w[b]
            last_end = b
        if last_end < F - 1:
            for k in range(last_end + 1, F):
                w[k] = held + (s[k] - held) * smooth((k - last_end) / max(1.0, F - 1 - last_end))
        if not ivs:
            w = s.copy()
        foot_w[e] = w
    # a foot standing through the whole wind-up and impact cannot follow a body moved by
    # more than slack: it steps in (or back) first, while the other foot still stands
    lifts = {}
    steps = []
    if float(np.hypot(delta[0], delta[1])) > slack:
        for e in FEET:
            m = masks.get(e)
            if m is None or e not in dense["p"]:
                continue
            iv = [(a, b) for a, b in cc.intervals(m) if a <= iS and b >= iC]
            if not iv:
                continue
            other = [o for o in FEET if o != e and o in masks]
            wend = iC
            for o in other:
                ivo = [(a, b) for a, b in cc.intervals(masks[o]) if a <= iS <= b]
                if ivo:
                    wend = min(wend, ivo[0][1])
            n = min(step_frames, wend - iS)
            if n < 4:
                continue
            a, b = iv[0]
            w = foot_w[e]
            lift = np.zeros(F)
            for k in range(iS, F):
                u = (k - iS) / float(n)
                w[k] = 1.0 if u >= 1 else smooth(u)
                if 0 < u < 1:
                    lift[k] = 0.05 * math.sin(math.pi * u)
            m = m.copy()
            m[iS + 1:iS + n] = False
            masks[e] = m
            lifts[e] = lift
            steps.append({"foot": e, "frames": [int(frames[iS]), int(frames[iS + n])],
                          "length_m": round(float(np.hypot(delta[0], delta[1])), 3)})
    for name, v in dense["p"].items():
        nv = np.zeros_like(v)
        ws = foot_w.get(name, s)
        for k in range(F):
            Rk = rz(th * ws[k])
            nv[k] = Rk @ (v[k] - pivot) + pivot + delta * ws[k]
        if name in lifts:
            nv[:, 2] += lifts[name]
        out["p"][name] = nv
    for name, v in dense["pole"].items():
        nv = np.zeros_like(v)
        ws = foot_w.get("foot_" + name[-1], s) if name.startswith("leg") else s
        for k in range(F):
            # a leg pole goes halfway between the body and its foot
            wk = 0.5 * (ws[k] + s[k]) if name.startswith("leg") else s[k]
            nv[k] = rz(th * wk) @ (v[k] - pivot) + pivot + delta * wk
        out["pole"][name] = nv
    for name, q in dense["q"].items():
        ws = foot_w.get(name, s)
        out["q"][name] = np.array([qmul(qyaw(th * ws[k]), q[k]) for k in range(F)])

    rep = {"impact_frame": C, "point": pt, "distance_from_m": round(d0, 3),
           "distance_to_m": round(dist, 3), "angle_deg": angle_deg,
           "shift_m": round(float(np.linalg.norm(delta[:2])), 3), "steps": steps}
    if reach:
        drop = reach_drop(out, masks, leg_length(doc))
        if drop.any():
            apply_drop(out, drop)
        rep["hips_drop_m"] = round(float(drop.max()), 4) if drop.any() else 0.0
    # how much longer (or shorter) the stride got: the gap between the feet at impact
    if all(e in out["p"] for e in FEET):
        g0 = float(np.linalg.norm((dense["p"]["foot_L"][iC] - dense["p"]["foot_R"][iC])[:2]))
        g1 = float(np.linalg.norm((out["p"]["foot_L"][iC] - out["p"]["foot_R"][iC])[:2]))
        rep["stance_change_m"] = round(g1 - g0, 3)
        if abs(g1 - g0) > STRETCH:
            rep["warning"] = (f"stance at impact changes by {g1 - g0:+.2f} m: past about "
                              f"{STRETCH} m the lunge looks stretched; a step-in clip reads better")
    orient = {}
    if any(k.get("orient") for k in doc["keys"]):
        for k, f in enumerate(frames):
            o = aj.orient_at(doc, int(f))
            if not o:
                continue
            o = copy.deepcopy(o)
            Rk = rz(th * s[k])
            for r in o.values():
                for fld in ("fwd", "up"):
                    if r.get(fld) is not None:
                        r[fld] = [round(float(x), 5) for x in Rk @ np.asarray(r[fld], float)]
            orient[int(f)] = o
    labels = {int(k["frame"]): k.get("label") for k in doc["keys"] if k.get("label")}
    d = dense_doc(doc, out, labels, orient)
    d["contacts"] = masks_to_contacts(frames, masks)
    tag = f"d{dist:.2f}_a{angle_deg:+.0f}"
    d["name"] = f"{doc.get('name', 'strike')}_{tag}"
    d["note"] = (f"warped: striking point at {dist:.2f} m from the start, turned "
                 f"{angle_deg:+.0f} deg; " + (doc.get("note") or ""))
    return d, rep


def variants(doc, distances=(None,), angles=(0.0,), **kw):
    out, reps = {}, {}
    for dist in distances:
        for ang in angles:
            d, r = warp(doc, dist, ang, **kw)
            out[d["name"]] = d
            reps[d["name"]] = r
    return out, reps
