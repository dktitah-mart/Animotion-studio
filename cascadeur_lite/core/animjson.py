"""Cascadeur Lite JSON animation format: 6 control points per key.

Pure Python + numpy, no Blender. An agent (or any script) can read,
write and resample these files without opening Blender; the add-on
converts them to FK keys and back.

Format "cascadeur-lite/anim", version 1 (see README / Doc for the full
description):

    {
      "format": "cascadeur-lite/anim", "version": 1,
      "units": "m", "up": "Z", "forward": "-Y", "fps": 30,
      "frame_range": [1, 36],
      "rig": {"leg_length": 0.9},
      "keys": [
        {"frame": 1, "label": "guard", "interp": "smooth",
         "p":    {"hips": [x, y, z], "chest": [...], "hand_L": [...], ...},
         "q":    {"hips": [w, x, y, z], ...},          # optional; world, or relative to
                                                       # the rest pose with top-level
                                                       # "q_space": "rest" (export default)
         "pole": {"leg_L": [x, y, z], "arm_R": [...]}  # optional
        }, ...
      ],
      "contacts": {"foot_L": [[1, 36]], "foot_R": [[1, 9], [16, 36]]},
      "events": [{"frame": 11, "type": "impact", "point": "hand_R",
                  "target": "enemy:chest", "hitstop": 2}],
      "props": {"weapon": {"hand": "R", "mass": 1.0}}
    }

Pose library, format "cascadeur-lite/poses": {"poses": {name: {"p":
..., "pole": ...}}} in root space: origin on the ground under the hips,
facing -Y, Z up, metres, for a character with "leg_length".
"""
import copy
import json
import math

import numpy as np

FORMAT = "cascadeur-lite/anim"
POSES_FORMAT = "cascadeur-lite/poses"
VERSION = 1
POINTS = ("hips", "chest", "hand_L", "hand_R", "foot_L", "foot_R",
          "head", "shoulder_L", "shoulder_R")   # head and shoulders optional
POLES = ("leg_L", "leg_R", "arm_L", "arm_R")
INTERP = ("smooth", "linear", "step")
ROT_WEIGHT = 0.1    # metres of error per radian when comparing rotations


# ------------------------------------------------------------------ io

def load(path_or_text):
    if isinstance(path_or_text, dict):
        return path_or_text
    s = str(path_or_text)
    if s.lstrip().startswith("{"):
        return json.loads(s)
    with open(s, encoding="utf-8") as fh:
        return json.load(fh)


_NUMLIST = None


def dump(doc, path=None, indent=1):
    """JSON with number lists ([x, y, z], [w, x, y, z]) kept on one line."""
    global _NUMLIST
    import re
    if _NUMLIST is None:
        _NUMLIST = re.compile(r"\[\s*(-?[\d.eE+-]+(?:,\s*-?[\d.eE+-]+)*)\s*\]")
    text = json.dumps(doc, indent=indent, ensure_ascii=False)
    text = _NUMLIST.sub(lambda m: "[" + ", ".join(x.strip() for x in m.group(1).split(",")) + "]", text)
    if path:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    return text


def new_doc(fps=30, frame_range=(1, 1), leg_length=None, name=None):
    d = {"format": FORMAT, "version": VERSION, "units": "m", "up": "Z",
         "forward": "-Y", "fps": fps, "frame_range": list(frame_range),
         "keys": [], "contacts": {}, "events": []}
    if name:
        d["name"] = name
    if leg_length:
        d["rig"] = {"leg_length": float(leg_length)}
    return d


def validate(doc):
    """Return a list of human-readable problems ([] means fine)."""
    err = []
    if doc.get("format") != FORMAT:
        err.append(f'format must be "{FORMAT}"')
    if doc.get("version", VERSION) > VERSION:
        err.append(f"version {doc.get('version')} is newer than this add-on ({VERSION})")
    keys = doc.get("keys") or []
    if not keys:
        err.append("no keys")
    frames = [k.get("frame") for k in keys]
    if any(not isinstance(f, (int, float)) for f in frames):
        err.append("every key needs a numeric frame")
    elif len(set(frames)) != len(frames):
        err.append("two keys on the same frame")
    for i, k in enumerate(keys):
        for name, v in (k.get("p") or {}).items():
            if name not in POINTS:
                err.append(f"key {i}: unknown point '{name}' (use {', '.join(POINTS)})")
            elif not _vec(v, 3):
                err.append(f"key {i}: p.{name} must be [x, y, z]")
        for name, v in (k.get("q") or {}).items():
            if name not in POINTS:
                err.append(f"key {i}: unknown point '{name}' in q")
            elif not _vec(v, 4):
                err.append(f"key {i}: q.{name} must be [w, x, y, z]")
        for name, v in (k.get("pole") or {}).items():
            if name not in POLES:
                err.append(f"key {i}: unknown pole '{name}' (use {', '.join(POLES)})")
            elif not _vec(v, 3):
                err.append(f"key {i}: pole.{name} must be [x, y, z]")
        if k.get("interp", "smooth") not in INTERP:
            err.append(f"key {i}: interp must be one of {INTERP}")
    for e, ivs in (doc.get("contacts") or {}).items():
        if e not in ("foot_L", "foot_R", "hand_L", "hand_R"):
            err.append(f"contact on unknown effector '{e}'")
        for iv in ivs:
            if not (isinstance(iv, (list, tuple)) and len(iv) == 2 and iv[0] <= iv[1]):
                err.append(f"contacts.{e}: intervals are [first, last] frames")
    for ev in doc.get("events") or []:
        if "frame" not in ev or "type" not in ev:
            err.append("each event needs frame and type")
    return err


def _vec(v, n):
    return isinstance(v, (list, tuple)) and len(v) == n and \
        all(isinstance(x, (int, float)) and math.isfinite(x) for x in v)


def sorted_keys(doc):
    return sorted(doc.get("keys") or [], key=lambda k: k["frame"])


def frame_range(doc):
    if doc.get("frame_range"):
        a, b = doc["frame_range"]
        return int(a), int(b)
    fr = [k["frame"] for k in doc["keys"]]
    return int(min(fr)), int(max(fr))


# ------------------------------------------------------------------ math

def _hermite(p0, p1, m0, m1, t):
    t2, t3 = t * t, t * t * t
    return ((2 * t3 - 3 * t2 + 1) * p0 + (t3 - 2 * t2 + t) * m0 +
            (-2 * t3 + 3 * t2) * p1 + (t3 - t2) * m1)


def _slerp(q0, q1, t):
    q0 = np.asarray(q0, float)
    q1 = np.asarray(q1, float)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
    else:
        th = math.acos(d)
        q = (math.sin((1 - t) * th) * q0 + math.sin(t * th) * q1) / math.sin(th)
    return q / np.linalg.norm(q)


def _track(keys, field, name):
    """(times, values, interp) for keys that define field[name]."""
    ts, vs, ip = [], [], []
    for k in keys:
        v = (k.get(field) or {}).get(name)
        if v is not None:
            ts.append(float(k["frame"]))
            vs.append(np.asarray(v, float))
            ip.append(k.get("interp", "smooth"))
    return ts, vs, ip


def _eval_pos(ts, vs, ip, frames):
    n = len(ts)
    out = np.zeros((len(frames), 3))
    if n == 0:
        return None
    if n == 1:
        out[:] = vs[0]
        return out
    T = np.array(ts)
    V = np.array(vs)
    # Catmull-Rom style tangents (per frame) for non-uniform spacing.
    # Zero tangent at both ends and at a key that is an extreme on every
    # axis, so a strike peak or a held pose does not overshoot.
    M = np.zeros_like(V)
    for i in range(1, n - 1):
        M[i] = (V[i + 1] - V[i - 1]) / (T[i + 1] - T[i - 1])
        d0, d1 = V[i] - V[i - 1], V[i + 1] - V[i]
        flat = (d0 * d1) <= 0          # extreme on that axis
        M[i][flat] = 0.0
    for j, f in enumerate(frames):
        if f <= T[0]:
            out[j] = V[0]
            continue
        if f >= T[-1]:
            out[j] = V[-1]
            continue
        i = int(np.searchsorted(T, f, side="right") - 1)
        h = T[i + 1] - T[i]
        t = (f - T[i]) / h
        mode = ip[i]
        if mode == "step":
            out[j] = V[i]
        elif mode == "linear":
            out[j] = V[i] + (V[i + 1] - V[i]) * t
        else:
            out[j] = _hermite(V[i], V[i + 1], M[i] * h, M[i + 1] * h, t)
    return out


def _eval_rot(ts, vs, ip, frames):
    if not ts:
        return None
    out = np.zeros((len(frames), 4))
    T = np.array(ts)
    for j, f in enumerate(frames):
        if f <= T[0]:
            out[j] = vs[0] / np.linalg.norm(vs[0])
            continue
        if f >= T[-1]:
            out[j] = vs[-1] / np.linalg.norm(vs[-1])
            continue
        i = int(np.searchsorted(T, f, side="right") - 1)
        t = (f - T[i]) / (T[i + 1] - T[i])
        if ip[i] == "step":
            t = 0.0
        elif ip[i] == "smooth":
            t = t * t * (3 - 2 * t)     # ease in/out, matches Bezier keys
        out[j] = _slerp(vs[i], vs[i + 1], t)
    return out


def contact_masks(doc, frames):
    frames = np.asarray(frames)
    out = {}
    for e, ivs in (doc.get("contacts") or {}).items():
        m = np.zeros(len(frames), bool)
        for a, b in ivs:
            m |= (frames >= a) & (frames <= b)
        out[e] = m
    return out


HOLD_TOL = 0.01    # m: a contact whose keys stay within this is held perfectly still
ROLL_RATIO = 2.5   # a rolling foot's ankle moves forward at most this much per metre it rises or drops (heel strike: about 1.6)
DRAG_TOL = 0.05     # a contact whose clean-up would move a frame more than this is a drag: left as keyed


def evaluate(doc, frames=None, clean_contacts=False):
    """Dense curves: {"frames", "p": {point: (F,3)}, "q": {point: (F,4)},
    "pole": {limb: (F,3)}}. An effector in contact is held still for the whole
    contact when its keys there stay put (within HOLD_TOL), so resampling never makes
    a planted foot slide; when the keys move (a foot rolling heel to toe) it goes
    straight from key to key, keeping the roll but not a slide (ROLL_RATIO), instead of
    being frozen in the contact's first pose. A doc keyed on every frame is left as is,
    unless clean_contacts=True (then its slide inside contacts is taken out too: the
    motion a resampled doc is compared with)."""
    keys = sorted_keys(doc)
    if frames is None:
        a, b = frame_range(doc)
        frames = list(range(a, b + 1))
    frames = np.asarray(frames, float)
    res = {"frames": frames, "p": {}, "q": {}, "pole": {}}
    for name in POINTS:
        v = _eval_pos(*_track(keys, "p", name), frames)
        if v is not None:
            res["p"][name] = v
        r = _eval_rot(*_track(keys, "q", name), frames)
        if r is not None:
            res["q"][name] = r
    for name in POLES:
        v = _eval_pos(*_track(keys, "pole", name), frames)
        if v is not None:
            res["pole"][name] = v
    kf = {}
    for k in keys:
        for e, v in (k.get("p") or {}).items():
            kf.setdefault(e, []).append((float(k["frame"]), np.asarray(v, float)))
    for e, mask in contact_masks(doc, frames).items():
        if e not in res["p"]:
            continue
        for a, b in _runs(mask):
            # the keys inside the contact say how the effector really moves while planted:
            # a foot rolling heel to toe lifts the ankle and moves it forward. Hold it only
            # when the keys agree it stays put; otherwise go straight from key to key, which
            # keeps the roll and still adds no overshoot (no slide) between them.
            pts = [(frames[a], res["p"][e][a].copy())]
            pts += [(f, v) for f, v in kf.get(e, []) if frames[a] < f < frames[b]]
            pts.append((frames[b], res["p"][e][b].copy()))
            spread = max(float(np.linalg.norm(v - pts[0][1])) for _, v in pts)
            if spread < HOLD_TOL or len(pts) < 3:
                res["p"][e][a:b + 1] = res["p"][e][a]
                if e in res["q"]:
                    res["q"][e][a:b + 1] = res["q"][e][a]
                continue
            xs = np.array([f for f, _ in pts])
            if not clean_contacts and len(pts) - 2 >= 0.8 * (b - a - 1):
                continue     # a key on (nearly) every frame: the source itself, nothing to fill in
            seg = np.stack([np.interp(frames[a:b + 1], xs, [v[c] for _, v in pts])
                            for c in range(3)], axis=1)
            # a roll moves the ankle forward only as much as it lifts it (an arc about the
            # heel or the toe); horizontal motion beyond that is a slide and is taken out
            lo = int(np.argmin(seg[:, 2]))
            anchor, zmin = seg[lo, :2].copy(), seg[lo, 2]
            raw = seg.copy()
            for j in range(len(seg)):
                dxy = seg[j, :2] - anchor
                n = float(np.linalg.norm(dxy))
                allow = ROLL_RATIO * max(0.0, seg[j, 2] - zmin - 0.002)
                if n > allow:
                    seg[j, :2] = anchor + dxy * (allow / n)
            # a foot dragged far while "in contact" (a limp body, a shove, a jump in the
            # source) is not a slide to clean: taking it out would only move the jump to
            # where the contact ends
            if float(np.linalg.norm(seg - raw, axis=1).max()) > DRAG_TOL:
                seg = raw
            res["p"][e][a:b + 1] = seg
    return res


def orient_at(doc, frame):
    """0.15: the "orient" of the keys (head and hand turns, see animio.orient_bone) at any
    frame: each role's fwd and up go straight between the two keys around the frame that
    have it (normalised), and hold before the first and after the last."""
    tracks = {}
    for k in sorted_keys(doc):
        for role, o in (k.get("orient") or {}).items():
            if o.get("fwd"):
                tracks.setdefault(role, []).append((float(k["frame"]), o))
    out = {}
    for role, tr in tracks.items():
        if frame <= tr[0][0]:
            o = dict(tr[0][1])
        elif frame >= tr[-1][0]:
            o = dict(tr[-1][1])
        else:
            for (fa, oa), (fb, ob) in zip(tr, tr[1:]):
                if fa <= frame <= fb:
                    t = (frame - fa) / max(1e-6, fb - fa)
                    o = dict(oa if t < 0.5 else ob)
                    for fld in ("fwd", "up"):
                        if oa.get(fld) and ob.get(fld):
                            v = (1 - t) * np.asarray(oa[fld], float) + t * np.asarray(ob[fld], float)
                            n = float(np.linalg.norm(v))
                            o[fld] = [round(float(x), 4) for x in (v / n if n > 1e-9 else np.asarray(ob[fld], float))]
                    if "w" in oa or "w" in ob:
                        o["w"] = (1 - t) * oa.get("w", 1.0) + t * ob.get("w", 1.0)
                    break
        out[role] = o
    return out


def _runs(mask):
    out, s = [], None
    for i, v in enumerate(mask):
        if v and s is None:
            s = i
        elif not v and s is not None:
            out.append((s, i - 1))
            s = None
    if s is not None:
        out.append((s, len(mask) - 1))
    return out


def error(dense_a, dense_b):
    """Per-frame error between two dense evaluations (metres)."""
    F = len(dense_a["frames"])
    e = np.zeros(F)
    for name, v in dense_a["p"].items():
        if name in dense_b["p"]:
            e = np.maximum(e, np.linalg.norm(v - dense_b["p"][name], axis=1))
    for name, v in dense_a.get("pole", {}).items():      # knee / elbow positions
        if name in dense_b.get("pole", {}):
            e = np.maximum(e, np.linalg.norm(v - dense_b["pole"][name], axis=1))
    for name, q in dense_a["q"].items():
        if name in dense_b["q"]:
            d = np.abs(np.sum(q * dense_b["q"][name], axis=1)).clip(0, 1)
            e = np.maximum(e, 2 * np.arccos(d) * ROT_WEIGHT)
    return e


# ------------------------------------------------------------------ keys

def key_from_dense(dense, i, label=None):
    k = {"frame": int(round(dense["frames"][i])), "interp": "smooth", "p": {}}
    for name, v in dense["p"].items():
        k["p"][name] = [round(float(x), 5) for x in v[i]]
    if dense["q"]:
        k["q"] = {n: [round(float(x), 6) for x in q[i]] for n, q in dense["q"].items()}
    if dense["pole"]:
        k["pole"] = {n: [round(float(x), 5) for x in v[i]] for n, v in dense["pole"].items()}
    if label:
        k["label"] = label
    return k


def locked_frames(doc, dense=None, peaks=True):
    """Frames a resample must keep: clip ends, contact starts/ends, event
    frames, keys marked "pin": true, and (peaks=True) strike peaks: the
    frame where a hand is furthest from the chest right after moving fast."""
    a, b = frame_range(doc)
    keep = {a, b}
    for ivs in (doc.get("contacts") or {}).values():
        for s, e in ivs:
            for f in (s, e):
                if a <= f <= b:
                    keep.add(int(f))
    for ev in doc.get("events") or []:
        if a <= ev["frame"] <= b:
            keep.add(int(ev["frame"]))
    for k in doc.get("keys") or []:
        if k.get("pin"):
            keep.add(int(k["frame"]))
    if peaks:
        if dense is None:
            dense = evaluate(doc)
        keep |= set(strike_peaks(doc, dense))
    return sorted(keep)


def strike_peaks(doc, dense, min_speed=2.0):
    fps = float(doc.get("fps", 30))
    fr = dense["frames"]
    out = []
    if "chest" not in dense["p"]:
        return out
    for h in ("hand_L", "hand_R"):
        if h not in dense["p"]:
            continue
        p = dense["p"][h]
        reach = np.linalg.norm(p - dense["p"]["chest"], axis=1)
        speed = np.linalg.norm(np.gradient(p, axis=0), axis=1) * fps
        for i in range(1, len(fr) - 1):
            if reach[i] >= reach[i - 1] and reach[i] > reach[i + 1]:
                lo = max(0, i - 5)
                if speed[lo:i + 1].max() >= min_speed:
                    out.append(int(round(fr[i])))
    return out


def _doc_with_keys(doc, dense, idx, labels):
    d = copy.deepcopy(doc)
    d["keys"] = [key_from_dense(dense, i, labels.get(int(round(dense["frames"][i]))))
                 for i in sorted(idx)]
    return d


def reduce_keys(doc, n_keys=None, tol=None, peaks=True):
    """Pick keys from the dense motion of doc.

    Keeps the locked frames (see locked_frames), then adds the frame with
    the largest error until there are n_keys keys or the error is below
    tol metres. Returns (new_doc, info)."""
    if n_keys is None and tol is None:
        tol = 0.01
    dense = evaluate(doc)
    # keys are read from the source, but the result is compared with the source minus
    # its slide inside contacts: a resampled doc never slides there (see evaluate), so
    # comparing with the sliding source would ask for a key on nearly every contact frame
    ref = evaluate(doc, clean_contacts=True)
    fr = [int(round(f)) for f in dense["frames"]]
    pos = {f: i for i, f in enumerate(fr)}
    labels = {int(k["frame"]): k["label"] for k in doc.get("keys", []) if k.get("label")}
    lock = locked_frames(doc, dense, peaks)
    idx = {pos[f] for f in lock if f in pos}
    warn = []
    if n_keys is not None and len(idx) > n_keys:
        warn.append(f"{len(idx)} frames are locked (contacts, events, peaks), "
                    f"so the result has {len(idx)} keys, not {n_keys}")
    while True:
        cur = _doc_with_keys(doc, dense, idx, labels)
        e = error(ref, evaluate(cur, dense["frames"]))
        worst = int(np.argmax(e))
        if n_keys is not None and len(idx) >= n_keys:
            break
        if n_keys is None and e[worst] <= tol:
            break
        if len(idx) >= len(fr):
            break
        if worst in idx or e[worst] < 1e-6:
            # motion already matched: more keys were asked for, so split
            # the longest gap (even spacing, like adding inbetweens)
            srt = sorted(idx)
            gaps = [(srt[j + 1] - srt[j], srt[j]) for j in range(len(srt) - 1)]
            g, start = max(gaps)
            if g < 2:
                break
            worst = start + g // 2
        idx.add(worst)
    info = {"keys": len(idx), "locked": lock, "max_error_m": float(e.max()),
            "warnings": warn}
    return cur, info


def resample(doc, n_keys=None, tol=None, peaks=True):
    """Change the number of keys while the motion, contacts, impacts and
    strike peaks stay put. Works both ways: fewer keys simplifies, more
    keys densifies (up to one per frame)."""
    return reduce_keys(doc, n_keys, tol, peaks)


def bake(doc):
    """One key per frame (what the add-on writes with 'all frames')."""
    dense = evaluate(doc)
    d = copy.deepcopy(doc)
    labels = {int(k["frame"]): k["label"] for k in doc.get("keys", []) if k.get("label")}
    d["keys"] = [key_from_dense(dense, i, labels.get(int(round(f))))
                 for i, f in enumerate(dense["frames"])]
    return d


# ------------------------------------------------------------------ timing

def shift(doc, after, n):
    """Move every key, contact bound and event after frame `after` by n."""
    d = copy.deepcopy(doc)
    for k in d["keys"]:
        if k["frame"] > after:
            k["frame"] += n
    for e, ivs in d.get("contacts", {}).items():
        d["contacts"][e] = [[s + n if s > after else s, t + n if t > after else t]
                            for s, t in ivs]
    for ev in d.get("events", []):
        if ev["frame"] > after:
            ev["frame"] += n
    if d.get("frame_range"):
        d["frame_range"][1] += n
    return d


def add_hitstop(doc, frame, n):
    """Freeze the pose for n frames at an impact (classic hit-stop):
    the motion after `frame` moves n frames later."""
    dense = evaluate(doc, [frame])
    d = shift(doc, frame, n)
    hold = key_from_dense(dense, 0, "hitstop")
    hold["frame"] = frame + n
    hold["interp"] = "smooth"
    if any(k.get("orient") for k in doc.get("keys") or []):
        hold["orient"] = orient_at(doc, frame)
    d["keys"] = [k for k in d["keys"] if k["frame"] != frame + n] + [hold]
    for k in d["keys"]:
        if k["frame"] == frame:
            k["interp"] = "step"
            k["pin"] = True
    if not any(k["frame"] == frame for k in d["keys"]):
        k0 = key_from_dense(dense, 0, "impact")
        k0["interp"], k0["pin"] = "step", True
        d["keys"].append(k0)
    d["keys"].sort(key=lambda k: k["frame"])
    return d


def retime(doc, factor, pivot=None):
    """Scale timing (factor 0.5 = twice as fast) around pivot frame."""
    d = copy.deepcopy(doc)
    a, b = frame_range(d)
    pivot = a if pivot is None else pivot
    f = lambda x: int(round(pivot + (x - pivot) * factor))  # noqa: E731
    for k in d["keys"]:
        k["frame"] = f(k["frame"])
    seen = set()
    d["keys"] = [k for k in d["keys"] if not (k["frame"] in seen or seen.add(k["frame"]))]
    for e, ivs in d.get("contacts", {}).items():
        d["contacts"][e] = [[f(s), f(t)] for s, t in ivs]
    for ev in d.get("events", []):
        ev["frame"] = f(ev["frame"])
    d["frame_range"] = [f(a), f(b)]
    return d


# ------------------------------------------------------------------ poses

def scale_doc(doc, k):
    """Scale positions about the ground point under the first hips key
    (retarget to a taller or shorter character by leg length)."""
    d = copy.deepcopy(doc)
    ks = sorted_keys(d)
    h0 = next((k_["p"]["hips"] for k_ in ks if "hips" in (k_.get("p") or {})), [0, 0, 0])
    o = np.array([h0[0], h0[1], 0.0])
    for key in d["keys"]:
        for field in ("p", "pole"):
            for n, v in (key.get(field) or {}).items():
                key[field][n] = [round(float(x), 5) for x in (o + (np.asarray(v) - o) * k)]
    for f in ("leg_length", "hip_drop", "ankle_height", "arm_length"):
        if d.get("rig", {}).get(f) is not None:
            d["rig"][f] = d["rig"][f] * k
    return d


TRUNK_POINTS = ("hips", "chest", "head", "shoulder_L", "shoulder_R")


def adapt_proportions(doc, dst, floor=0.0):
    """Fit a doc from one skeleton to another of the same leg length but other proportions.

    dst: {"hip_drop", "ankle_height"} of the target rig (see animio.proportions); the doc's
    own values come from doc["rig"]. hip_drop is how far the hip joints sit from the hips
    point along hips->chest: SOMA's hips point is level with its hip joints, a MetaHuman
    pelvis sits above them, so the same hips target leaves the other skeleton's legs short.
    The trunk points move along hips->chest so the hip joints land where the source's were.
    ankle_height is the ankle over the sole: a foot near the floor moves up or down by the
    difference so the sole, not the ankle, stays where the source put it.
    Returns (doc, {"hip_shift_m", "ankle_shift_m"})."""
    rig = doc.get("rig") or {}
    d = copy.deepcopy(doc)
    hd = None
    if rig.get("hip_drop") is not None and dst.get("hip_drop") is not None:
        hd = float(rig["hip_drop"]) - float(dst["hip_drop"])
        if abs(hd) < 0.003:
            hd = None
    ad = None
    if rig.get("ankle_height") is not None and dst.get("ankle_height") is not None:
        ad = float(dst["ankle_height"]) - float(rig["ankle_height"])
        if abs(ad) < 0.003:
            ad = None
    if hd is None and ad is None:
        return d, {}
    src_ankle = float(rig.get("ankle_height") or 0.08)
    for key in d["keys"]:
        p = key.get("p") or {}
        if hd is not None and "hips" in p:
            top = p.get("chest") or p.get("head")
            u = np.asarray(top, float) - np.asarray(p["hips"], float) if top else np.array([0, 0, 1.0])
            n = np.linalg.norm(u)
            u = u / n if n > 1e-6 else np.array([0, 0, 1.0])
            for name in TRUNK_POINTS:
                if name in p:
                    p[name] = [round(float(x), 5) for x in np.asarray(p[name], float) + u * hd]
        if ad is not None:
            for name in ("foot_L", "foot_R"):
                if name in p:
                    z = float(p[name][2]) - floor
                    w = float(np.clip(1.0 - (z - src_ankle - 0.05) / 0.10, 0.0, 1.0))
                    p[name] = [p[name][0], p[name][1], round(float(p[name][2]) + ad * w, 5)]
    d.setdefault("rig", {})
    for f in ("hip_drop", "ankle_height"):
        if dst.get(f) is not None:
            d["rig"][f] = float(dst[f])
    return d, {"hip_shift_m": round(hd, 4) if hd else 0.0,
               "ankle_shift_m": round(ad, 4) if ad else 0.0}


def _heading_matrix(heading_deg):
    """Rotation about Z; heading 0 = facing -Y."""
    h = math.radians(heading_deg)
    c, s = math.cos(h), math.sin(h)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def pose_to_world(pose, root=(0, 0, 0), heading_deg=0.0, scale=1.0):
    """Root-space template -> world-space p/pole dicts."""
    R = _heading_matrix(heading_deg)
    r = np.asarray(root, float)
    out = {}
    for field in ("p", "pole"):
        if pose.get(field):
            out[field] = {n: [round(float(x), 5) for x in (R @ (np.asarray(v) * scale) + r)]
                          for n, v in pose[field].items()}
    return out


def world_to_pose(key):
    """World key -> root-space template (origin under the hips)."""
    hips = np.asarray(key["p"]["hips"], float)
    root = np.array([hips[0], hips[1], 0.0])
    out = {}
    for field in ("p", "pole"):
        if key.get(field):
            out[field] = {n: [round(float(x), 5) for x in (np.asarray(v) - root)]
                          for n, v in key[field].items()}
    return out


def key_from_pose(library, name, frame, root=(0, 0, 0), heading_deg=0.0,
                  leg_length=None, label=None, interp="smooth"):
    lib = load(library)
    pose = lib["poses"][name]
    scale = 1.0
    src = pose.get("leg_length", lib.get("leg_length"))
    if leg_length and src:
        scale = leg_length / src
    k = {"frame": int(frame), "label": label or name, "interp": interp}
    k.update(pose_to_world(pose, root, heading_deg, scale))
    return k


# ------------------------------------------------------------------ cli

def _cli(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Cascadeur Lite JSON tools (no Blender needed)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("file")
    r = sub.add_parser("resample")
    r.add_argument("file")
    r.add_argument("--keys", type=int)
    r.add_argument("--tol", type=float, help="max error in metres")
    r.add_argument("--no-peaks", action="store_true")
    r.add_argument("-o", "--out")
    h = sub.add_parser("hitstop")
    h.add_argument("file")
    h.add_argument("--frame", type=int, required=True)
    h.add_argument("--frames", type=int, default=2)
    h.add_argument("-o", "--out")
    t = sub.add_parser("retime")
    t.add_argument("file")
    t.add_argument("--factor", type=float, required=True)
    t.add_argument("-o", "--out")
    a = ap.parse_args(argv)
    doc = load(a.file)
    if a.cmd == "validate":
        problems = validate(doc)
        print(json.dumps({"ok": not problems, "problems": problems}, ensure_ascii=False))
        return 0 if not problems else 1
    if a.cmd == "resample":
        out, info = resample(doc, a.keys, a.tol, not a.no_peaks)
        print(json.dumps(info), file=__import__("sys").stderr)
    elif a.cmd == "hitstop":
        out = add_hitstop(doc, a.frame, a.frames)
    else:
        out = retime(doc, a.factor)
    text = dump(out, a.out)
    if not a.out:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
