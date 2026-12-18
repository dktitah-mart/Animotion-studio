"""0.20: secondary motion (no Blender needed): overlap on the body and swinging props.

The idea of Cascadeur's secondary-motion slider, kept simple: what is loosely attached
keeps going for a moment when what carries it stops or turns, then settles.

overlap(doc, amount): a damped spring on chosen points (head, hands by default). Each
point is a particle pulled toward where the animation puts it; the spring is soft enough to
lag a few frames and, under-damped, overshoot a little. The difference is added back,
limited so a hand never leaves the arm. Loops (doc["loop"]) are run several times round
and the last pass is kept, so the result still loops.

props(doc, kit): tracks for things that hang or are held, written to doc["props"] as world
position + rotation per frame (root space, -Y forward, Z up):
  - "scabbard": a pendulum from the belt (the legionary wore the gladius on the right),
    gravity, air damping, kept inside a cone so it does not swing through the thigh;
  - "shield": the scutum's grip follows the left hand; its face lags the forearm's turn on
    a rotational spring.
In Blender api.secondary() bakes them onto empties (or objects you name), ready to parent
your shield and scabbard meshes to, or to copy into prop bones.

Springs: x'' = w^2 (target - x) - 2 zeta w x', w = 2 pi freq. freq ~ how fast it follows,
zeta < 1 overshoots, zeta = 1 settles without overshoot.
"""
import math

import numpy as np

from .strikes import _quat

# freq (Hz), zeta, max offset (m) per part; parents that carry them
OVERLAP = {
    "head": (2.6, 0.55, 0.035),
    "hand_L": (2.4, 0.5, 0.05),
    "hand_R": (2.4, 0.5, 0.05),
    "chest": (3.2, 0.6, 0.02),
}


def _frames(doc):
    return [int(k["frame"]) for k in doc["keys"]]


def _track(doc, name):
    return np.array([k["p"][name] for k in doc["keys"]], float)


def _drift(doc):
    """The steady travel of the body (per key): springs only feel changes of speed, so a
    walk forward must not drag every particle behind (inertia does not mind steady speed)."""
    h = _track(doc, "hips")
    n = len(h)
    step = (h[-1] - h[0]) / max(1, n - 1)
    step[2] = 0.0
    return np.outer(np.arange(n), step)


def _spring(target, fps, freq, zeta, loop, passes=4, sub=4):
    """Particle following target (n x 3) on a damped spring; returns positions."""
    n = len(target)
    w = 2 * math.pi * freq
    dt = 1.0 / fps / sub
    x = target[0].copy()
    v = np.zeros(3)
    out = np.zeros_like(target)
    runs = passes if loop else 1
    last = n - 1 if loop else n       # in a loop the last key repeats the first
    for r in range(runs):
        for i in range(last):
            t0 = target[i]
            t1 = target[(i + 1) % last] if loop else target[min(i + 1, n - 1)]
            out[i] = x
            for s in range(sub):
                tg = t0 + (t1 - t0) * (s / sub)
                a = w * w * (tg - x) - 2 * zeta * w * v
                v = v + a * dt
                x = x + v * dt
    if loop:
        out[n - 1] = out[0]           # damped: after a few passes it repeats itself
    else:
        out[n - 1] = x
    return out


def overlap(doc, amount=1.0, parts=None):
    """Add follow-through to points of a key-per-frame doc (in place; also returned)."""
    if amount <= 0:
        return doc
    fps = float(doc.get("fps", 30))
    loop = bool(doc.get("loop"))
    parts = parts or [p for p in ("chest", "head", "hand_L", "hand_R") if p in doc["keys"][0]["p"]]
    report = {}
    for p in parts:
        freq, zeta, lim = OVERLAP.get(p, (2.5, 0.5, 0.05))
        freq = freq / max(0.3, amount) ** 0.5          # more amount: softer, longer lag
        dr = _drift(doc)
        tgt = _track(doc, p) - dr
        sim = _spring(tgt, fps, freq, zeta, loop)
        off = (sim - tgt) * min(1.5, amount)
        nrm = np.linalg.norm(off, axis=1, keepdims=True)
        off = np.where(nrm > lim, off * (lim / np.maximum(nrm, 1e-9)), off)
        for k, o in zip(doc["keys"], off):        # (the drift cancels in the offset)
            k["p"][p] = [round(float(a + b), 5) for a, b in zip(k["p"][p], o)]
        report[p] = round(float(np.max(np.linalg.norm(off, axis=1))), 4)
    doc.setdefault("secondary", {})["overlap"] = {"amount": amount, "max_offset_m": report}
    return doc


def _pendulum(pivot, R_body, fps, length, loop, rest_dir, cone_deg=40.0, damping=1.2,
              strap_hz=0.0, passes=4, sub=8):
    """A rod of `length` hanging from pivot (n x 3); returns the tip (n x 3). rest_dir and
    the cone are in the body frame R_body (n x 3 x 3). strap_hz > 0: the straps or rings
    also pull it back toward rest_dir (a spring of that frequency), as a belted scabbard."""
    ks = (2 * math.pi * strap_hz) ** 2
    n = len(pivot)
    dt = 1.0 / fps / sub
    g = np.array([0.0, 0.0, -9.81])
    tip = pivot[0] + R_body[0] @ rest_dir * length
    prev = tip.copy()
    last = n - 1 if loop else n
    out = np.zeros_like(pivot)
    cosc = math.cos(math.radians(cone_deg))
    for r in range(passes if loop else 1):
        for i in range(last):
            p0 = pivot[i]
            p1 = pivot[(i + 1) % last] if loop else pivot[min(i + 1, n - 1)]
            R = R_body[i]
            out[i] = tip
            for s in range(sub):
                pv = p0 + (p1 - p0) * ((s + 1) / sub)
                vel = (tip - prev) * (1.0 - damping * dt)
                prev = tip.copy()
                rd = R @ rest_dir
                tip = tip + vel + (g + ks * (pv + rd * length - tip)) * dt * dt
                d = tip - pv
                d = d / max(1e-9, np.linalg.norm(d))
                # keep it in a cone around its rest direction (the thigh, the body)
                c = float(d @ rd)
                if c < cosc:
                    perp = d - rd * c
                    perp /= max(1e-9, np.linalg.norm(perp))
                    d = rd * cosc + perp * math.sqrt(1 - cosc * cosc)
                tip = pv + d * length
    if loop:
        out[n - 1] = out[0]
    else:
        out[n - 1] = tip
    return out


def _frame_from(fwd, up):
    """Rotation whose -Y is fwd and Z is near up (the library's facing convention)."""
    y = -fwd / max(1e-9, np.linalg.norm(fwd))
    x = np.cross(y, up)
    x /= max(1e-9, np.linalg.norm(x))
    z = np.cross(x, y)
    return np.column_stack([x, y, z])


def _body_frames(doc):
    out = []
    for k in doc["keys"]:
        p = k["p"]
        if "shoulder_L" in p and "shoulder_R" in p:
            x = np.array(p["shoulder_L"]) - np.array(p["shoulder_R"])
        else:
            x = np.array([1.0, 0.0, 0.0])
        x[2] = 0.0
        x /= max(1e-9, np.linalg.norm(x))
        z = np.array([0.0, 0.0, 1.0])
        y = np.cross(z, x)
        out.append(np.column_stack([x, y, z]))
    return np.array(out)


def props(doc, kit=None, scabbard=True, shield=None):
    """Write doc["props"]: per-frame {"p": [x,y,z], "q": [w,x,y,z]} for a scabbard and/or a
    shield. kit (core.load) decides the defaults: a shield only when it is held in the left
    hand."""
    from . import load as _load
    e = _load.effects(kit) if kit is not None else None
    if shield is None:
        shield = bool(e and e["shield_L"])
    fps = float(doc.get("fps", 30))
    loop = bool(doc.get("loop"))
    B = _body_frames(doc)
    dr = _drift(doc)
    hips = _track(doc, "hips") - dr
    out = {}
    if scabbard:
        # belt on the right hip, a little behind; the rod is the scabbard's line,
        # resting down, slightly forward-and-back tilted as it was worn
        piv = hips + np.einsum("nij,j->ni", B, np.array([-0.17, 0.03, -0.02]))
        rest = np.array([0.0, 0.3, -1.0])          # worn tilted, the hilt forward
        rest /= np.linalg.norm(rest)
        L = 0.55
        tip = _pendulum(piv, B, fps, L, loop, rest, cone_deg=30.0, damping=4.0, strap_hz=1.3)
        tr = []
        for i in range(len(piv)):
            d = tip[i] - piv[i]
            # scabbard frame: Z along the blade toward the chape, -Y the body's forward
            z = d / max(1e-9, np.linalg.norm(d))
            fwd = B[i] @ np.array([0.0, -1.0, 0.0])
            x = np.cross(fwd, z)
            x /= max(1e-9, np.linalg.norm(x))
            y = np.cross(z, x)
            R = np.column_stack([x, y, z])
            tr.append({"p": [round(float(c), 5) for c in piv[i] + dr[i]],
                       "q": [round(float(c), 6) for c in _quat(R)]})
        swing = [math.degrees(math.acos(max(-1, min(1, float(((tip[i] - piv[i]) / L) @ (B[i] @ rest))))))
                 for i in range(len(piv))]
        out["scabbard"] = {"attach": "hips", "length_m": L, "track": tr,
                           "swing_deg_max": round(max(swing), 2)}
    if shield and "hand_L" in doc["keys"][0]["p"]:
        hand = _track(doc, "hand_L") - dr
        sh = (_track(doc, "shoulder_L") - dr) if "shoulder_L" in doc["keys"][0]["p"] else hand + np.array([0, 0.2, 0.3])
        # face direction: forward of the body, tilted by the forearm; a soft rotational
        # spring = a spring on a point 0.5 m in front of the grip
        carry_ = (doc.get("walk") or {}).get("shield_carry")
        side_carry = carry_ == "side"
        over = carry_ == "overhead"             # 0.37 testudo: the face looks up
        face_dir = (np.array([0.485, -0.12, 0.055]) if side_carry else
                    np.array([0.0, -0.05, 0.5]) if over else np.array([0.0, -0.5, 0.0]))
        face_t = np.array([hand[i] + B[i] @ face_dir for i in range(len(hand))])
        face = _spring(face_t, fps, 2.2 if side_carry else 2.0, 0.6 if side_carry else 0.5, loop)
        top_k = 0.06 if side_carry else 0.25
        top_up = (np.array([-0.055, 0.0, 0.5]) if side_carry else
                  np.array([0.0, -0.5, 0.0]) if over else np.array([0.0, 0.0, 0.5]))
        top_t = np.array([hand[i] + B[i] @ top_up + top_k * (hand[i] - sh[i])
                          for i in range(len(hand))])
        top = _spring(top_t, fps, 1.8, 0.45, loop)
        tr, lag = [], []
        # Subtle vertical & lateral mass spring on the grip itself (3.6 Hz) so a 6.5 kg scutum feels weighty
        grip_pos = _spring(hand, fps, 3.6, 0.58, loop) if side_carry else hand
        for i in range(len(hand)):
            fwd = face[i] - hand[i]
            up = top[i] - hand[i]
            R = _frame_from(fwd, up)
            gp = hand[i] + np.clip(grip_pos[i] - hand[i], -0.012, 0.012)
            tr.append({"p": [round(float(c), 5) for c in gp + dr[i]],
                       "q": [round(float(c), 6) for c in _quat(R)]})
            f0 = face_t[i] - hand[i]
            lag.append(math.degrees(math.acos(max(-1.0, min(1.0, float(fwd @ f0) / max(1e-9, np.linalg.norm(fwd) * np.linalg.norm(f0)))))))
        out["shield"] = {"attach": "hand_L", "track": tr, "lag_deg_max": round(max(lag), 2)}
    for pr in out.values():                     # one hemisphere: no flips between keys
        prev = None
        for t in pr["track"]:
            q = np.array(t["q"])
            if prev is not None and float(q @ prev) < 0:
                q = -q
                t["q"] = [round(float(c), 6) for c in q]
            prev = q
    doc["props"] = out
    doc.setdefault("secondary", {})["props"] = sorted(out)
    return doc
