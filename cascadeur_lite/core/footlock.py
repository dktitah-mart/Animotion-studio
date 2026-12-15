"""0.16: offline foot locking on a JSON clip (no Blender needed).

The idea comes from foot placement in UE's Game Animation Sample (GASP): a standing foot is
pinned to the ground, and the pelvis goes down when a leg cannot reach its foot. A game does
that every frame at runtime; a baked clip only needs it once, before baking. The add-on's
own pass on the bones is api.lock_feet (Blender); this one works on the 6-point JSON, for an
agent building clips with strikes, warp and stitch before they reach Blender.

lock_feet(doc) returns a doc keyed on every frame where
  - each foot stands on the frames it is in contact (the doc's contacts, or found from
    height and speed when the doc has none for that foot),
  - a standing foot does not slide (it stays on one spot, the roll aside),
  - a standing foot is on the floor: not under it, and not hanging just above it,
  - the hips go down, ramped, on the frames a leg cannot reach its standing foot.
"""
import copy
import math

import numpy as np

from . import animjson as aj
from . import contacts as cc

SOLE = 0.04          # a foot point's height when it stands flat (the library's convention)
REACH = 0.965        # hip joint to ankle at most this share of the leg
ANKLE = 0.045        # ankle above the foot point, for a 0.9 m leg
FEET = ("foot_L", "foot_R")


# ------------------------------------------------------------------ small maths

def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def qrot(q, v):
    w, x, y, z = q
    u = np.array([x, y, z])
    v = np.asarray(v, float)
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def qyaw(a):
    return np.array([math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)])


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def smooth(t):
    t = min(1.0, max(0.0, float(t)))
    return t * t * (3 - 2 * t)


def heading(dense, i):
    """Facing direction (unit, horizontal) of the body at frame index i: from the hips
    rotation if the doc has one (rest faces -Y), else from the shoulders, else -Y."""
    q = dense["q"].get("hips")
    if q is not None:
        f = qrot(q[i], (0.0, -1.0, 0.0))
    elif "shoulder_L" in dense["p"] and "shoulder_R" in dense["p"]:
        lat = dense["p"]["shoulder_L"][i] - dense["p"]["shoulder_R"][i]
        f = np.cross(lat, (0.0, 0.0, 1.0))
    else:
        f = np.array([0.0, -1.0, 0.0])
    f = np.array([f[0], f[1], 0.0])
    n = float(np.linalg.norm(f))
    return f / n if n > 1e-6 else np.array([0.0, -1.0, 0.0])


def leg_length(doc, default=0.9):
    return float((doc.get("rig") or {}).get("leg_length") or default)


def dense_doc(doc, dense, labels=None, extra=None):
    """A doc with one key per frame from dense curves, orient and labels carried."""
    d = copy.deepcopy(doc)
    labels = labels or {}
    keys = []
    for i, f in enumerate(dense["frames"]):
        k = aj.key_from_dense(dense, i, labels.get(int(round(f))))
        k["interp"] = "linear"
        o = (extra or {}).get(int(round(f)))
        if o:
            k["orient"] = o
        keys.append(k)
    d["keys"] = keys
    d["frame_range"] = [int(dense["frames"][0]), int(dense["frames"][-1])]
    return d


def masks_to_contacts(frames, masks):
    out = {}
    for e, m in masks.items():
        ivs = [[int(frames[a]), int(frames[b])] for a, b in cc.intervals(m)]
        if ivs:
            out[e] = ivs
    return out


# ------------------------------------------------------------------ reach

def reach_drop(dense, masks, leg, weights=None, reach=REACH, hip_half=None, ramp=3):
    """Per-frame hips drop (m) so each standing leg reaches its foot with a bend."""
    F = len(dense["frames"])
    hip_half = 0.1 * leg / 0.9 if hip_half is None else hip_half
    ankle = ANKLE * leg / 0.9
    L = leg * reach
    drop = np.zeros(F)
    for e in FEET:
        if e not in dense["p"] or e not in masks:
            continue
        w = weights[e] if weights is not None else masks[e].astype(float)
        side = 1.0 if e.endswith("L") else -1.0
        for i in range(F):
            if w[i] <= 0:
                continue
            fwd = heading(dense, i)
            lat = np.cross((0.0, 0.0, 1.0), fwd)    # the character's left (+X facing -Y)
            H = dense["p"]["hips"][i] + lat * hip_half * side
            A = dense["p"][e][i] + np.array([0.0, 0.0, ankle])
            d = A - H
            if float(np.linalg.norm(d)) <= L:
                continue
            h = float(np.hypot(d[0], d[1]))
            need = (H[2] - A[2]) - math.sqrt(max(L * L - h * h, 0.0))
            drop[i] = max(drop[i], min(max(need, 0.0), 0.25 * leg) * float(w[i]))
    if drop.any() and ramp > 0:
        n = len(drop)
        mx = np.array([drop[max(0, i - ramp):i + ramp + 1].max() for i in range(n)])
        drop = np.array([mx[max(0, i - ramp):i + ramp + 1].mean() for i in range(n)])
    return drop


def apply_drop(dense, drop, keep=()):
    """Lower everything but the feet (and `keep`) by drop; leg poles by half."""
    for name, v in dense["p"].items():
        if name in FEET or name in keep:
            continue
        v[:, 2] -= drop
    for name, v in dense["pole"].items():
        v[:, 2] -= drop * (1.0 if name.startswith("arm") else 0.5)


# ------------------------------------------------------------------ lock

def lock_feet(doc, detect="auto", fade=3, floor=0.0, reach=REACH, height_tol=0.03,
              speed_tol=0.5, snap=0.08):
    """Foot locking on a JSON clip. detect: "auto" (find contacts for a foot the doc gives
    none), True (always find them) or False (only the doc's). A standing foot up to `snap`
    m above the floor is put down on it. Returns (doc, report)."""
    leg = leg_length(doc)
    fps = float(doc.get("fps", 30))
    dense = aj.evaluate(doc, clean_contacts=True)
    frames = dense["frames"]
    F = len(frames)
    given = aj.contact_masks(doc, frames)
    masks, found = {}, []
    for e in FEET:
        if e not in dense["p"]:
            continue
        if detect is True or (detect == "auto" and not given.get(e, np.zeros(F, bool)).any()):
            masks[e] = cc.detect({e: {"p": dense["p"][e]}}, fps, height_tol=height_tol,
                                 speed_tol=speed_tol, ground=floor + SOLE)[e]
            found.append(e)
        else:
            masks[e] = given.get(e, np.zeros(F, bool))
    sole = floor + SOLE * leg / 0.9
    rep = {"contacts_found": found, "slide_removed_m": {}, "put_down_m": {}, "raised_m": {}}
    weights = {}
    for e, m in masks.items():
        P = dense["p"][e]
        w = cc.lock_weights(m, fade)
        weights[e] = np.where(m, 1.0, 0.0)
        ivs = cc.intervals(m)
        T = P.copy()
        owner = np.full(F, -1)
        for k, (a, b) in enumerate(ivs):
            seg = P[a:b + 1]
            mid = a + int(np.argmin(seg[:, 2]))       # the flattest frame is the spot
            zmin = float(seg[:, 2].min())
            dz = 0.0
            if zmin < sole:
                dz = sole - zmin                            # under the floor: up
            elif zmin - sole <= snap:
                dz = sole - zmin                            # hanging just above: down
            roll = seg[:, 2] - zmin > 0.01                  # heel or toe up: keep its arc
            T[a:b + 1, :2] = np.where(roll[:, None], seg[:, :2], P[mid, :2])
            T[a:b + 1, 2] = seg[:, 2] + dz
            owner[a:b + 1] = k
            rep["slide_removed_m"][e] = round(max(rep["slide_removed_m"].get(e, 0.0),
                                                  float(np.linalg.norm(seg[:, :2] - T[a:b + 1, :2],
                                                                       axis=1).max())), 4)
            key = "put_down_m" if dz < 0 else "raised_m"
            if abs(dz) > 1e-4:
                rep[key][e] = round(max(rep[key].get(e, 0.0), abs(dz)), 4)
            # the ramp frames around the contact go toward its spot (and height shift)
            for j in list(range(max(0, a - fade), a)) + list(range(b + 1, min(F, b + fade + 1))):
                if owner[j] < 0 and w[j] > 0:
                    T[j, :2] = P[mid, :2]
                    T[j, 2] = max(P[j, 2] + dz, sole)
        P[:] = P + w[:, None] * (T - P)
        if e in dense["q"]:
            q = dense["q"][e]
            for a, b in ivs:
                q[a:b + 1] = q[a + int(np.argmin(P[a:b + 1, 2]))]
    drop = reach_drop(dense, masks, leg, weights, reach)
    apply_drop(dense, drop)
    rep["hips_drop_m"] = round(float(drop.max()), 4) if drop.any() else 0.0
    on = np.nonzero(drop > 0.001)[0]
    rep["hips_drop_frames"] = [int(frames[on[0]]), int(frames[on[-1]])] if len(on) else []
    labels = {int(k["frame"]): k.get("label") for k in doc["keys"] if k.get("label")}
    has_or = any(k.get("orient") for k in doc["keys"])
    orient = {int(f): aj.orient_at(doc, int(f)) for f in frames} if has_or else None
    out = dense_doc(doc, dense, labels, orient)
    out["contacts"] = masks_to_contacts(frames, masks)
    rep["contacts"] = out["contacts"]
    return out, rep
