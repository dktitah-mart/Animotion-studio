"""Impulse from a strike into the victim's reaction. Numpy only, works on
"cascadeur-lite/anim" JSON docs (see animjson.py), so an agent can run it
without Blender.

Model, deliberately small:

1. Weapon speed: the velocity of the striking point (event "point") in
   the last frames before the impact event, read from the attacker's
   curves (or given as event "velocity").
2. Impulse: the weapon plus the part of the body behind it ("effective
   mass", set by the strike kind) hits the victim inelastically:
       J = m_eff * M / (m_eff + M) * (1 + e) * v * gain
   e is 0 for a cut or a thrust, more for blunt hits; gain is a game-feel
   multiplier (1 = plain physics, 2-4 = what action games usually show).
3. Reaction:
   - the centre of mass gets dv = J / M;
   - the upper body turns about the hips with the angular impulse of J
     around the upper-body centre: a hit to the belly folds the victim
     forward, a hit to the chest or head throws the torso back; the head
     and arms lag behind and then overshoot (whip);
   - balance by the capture point of the inverted pendulum
     (xi = com + dv / sqrt(g / z)): inside the feet the victim only
     sways; outside, one or two recovery steps; further than two steps
     can reach, or dv above the fall speed, a fall.
4. Hit-stop: the victim holds the impact pose for the event's "hitstop"
   frames, like the attacker (hit() also adds the hit-stop to the
   attacker so the two stay in sync).

Rotations (q) are not produced: the result is points and poles, which
the add-on turns into FK with IK on any rig.
"""
import copy
import math

import numpy as np

from . import animjson as aj
from . import balance

G = 9.81
UP = np.array([0.0, 0.0, 1.0])

# extra mass behind the weapon (kg) and restitution, by kind of strike
KINDS = {      # speed: a typical striking-point speed at contact, m/s
    "thrust": {"body": 3.5, "e": 0.0, "speed": 5.0},
    "slash": {"body": 2.5, "e": 0.0, "speed": 7.0},
    "blunt": {"body": 3.5, "e": 0.3, "speed": 6.0},
    "bash": {"body": 20.0, "e": 0.2, "speed": 3.5},    # shield bash: the body is behind the shield
    "kick": {"body": 10.0, "e": 0.2, "speed": 6.0},
    "punch": {"body": 2.5, "e": 0.2, "speed": 6.0},
}
SLOW = 0.5     # a strike slower than this share of the kind's typical speed is raised to it
PARTS = ("hips", "belly", "chest", "head", "shoulder_L", "shoulder_R", "leg_L", "leg_R")


# ------------------------------------------------------------------ helpers

HANG_STRAIGHT = 0.9      # hand-shoulder distance / arm length of a "straight" arm
HANG_DOWN = 0.75         # cos of the largest angle from straight down of a "hanging" arm


def _rot(axis, ang):
    """Rotation matrix about a unit axis (Rodrigues)."""
    a = np.asarray(axis, float)
    n = np.linalg.norm(a)
    if n < 1e-9 or abs(ang) < 1e-12:
        return np.eye(3)
    a = a / n
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def _flat(v):
    v = np.array(v, float)
    v[2] = 0.0
    return v


def _unit(v, fallback=(0, -1, 0)):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.asarray(fallback, float)


def _outside_torso(p, hips, head, r, out_dir):
    """Push a point out of the capsule hips-head of radius r, towards its side."""
    p = np.asarray(p, float).copy()
    a, b = np.asarray(hips, float), np.asarray(head, float)
    ab = b - a
    t = float(np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-9), 0.0, 1.0))
    c = a + ab * t
    off = p - c
    dist = float(np.linalg.norm(off))
    if dist >= r:
        return p
    side = np.asarray(out_dir, float)
    side = side - ab * np.dot(side, ab) / max(np.dot(ab, ab), 1e-9)
    perp = off - ab * np.dot(off, ab) / max(np.dot(ab, ab), 1e-9)
    dirn = perp / max(np.linalg.norm(perp), 1e-9) + 0.7 * side / max(np.linalg.norm(side), 1e-9)
    dirn /= max(np.linalg.norm(dirn), 1e-9)
    return c + dirn * r


HEAD_MAX = math.radians(15)     # head against the chest in a sway or step reaction
HEAD_RATE = math.radians(150)   # how fast that lag may change (degrees a second)
NECK_AT = 0.65                  # the neck joint, as a share of chest -> head (SOMA 0.66)


def _seg_closest(p0, p1, q0, q1):
    """Closest points of segments p0-p1 and q0-q1: (point on p, point on q)."""
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a, e, f = float(d1 @ d1), float(d2 @ d2), float(d2 @ r)
    if a < 1e-12 and e < 1e-12:
        return p0, q0
    if a < 1e-12:
        return p0, q0 + d2 * float(np.clip(f / e, 0.0, 1.0))
    c = float(d1 @ r)
    if e < 1e-12:
        return p0 + d1 * float(np.clip(-c / a, 0.0, 1.0)), q0
    b = float(d1 @ d2)
    den = a * e - b * b
    sp = float(np.clip((b * f - c * e) / den, 0.0, 1.0)) if den > 1e-12 else 0.0
    tq = (b * sp + f) / e
    if tq < 0.0:
        tq, sp = 0.0, float(np.clip(-c / a, 0.0, 1.0))
    elif tq > 1.0:
        tq, sp = 1.0, float(np.clip((b - c) / a, 0.0, 1.0))
    return p0 + d1 * sp, q0 + d2 * tq


def _elbow(S, H, pole, l1, l2):
    """Two-bone IK in points: (elbow, wrist) for shoulder S, wrist target H, pole point."""
    v = H - S
    dist = float(np.linalg.norm(v))
    u = v / dist if dist > 1e-9 else np.array([0.0, 0.0, -1.0])
    dist = min(max(dist, abs(l1 - l2) + 1e-4), l1 + l2 - 1e-4)
    a = (l1 * l1 - l2 * l2 + dist * dist) / (2 * dist)
    h = math.sqrt(max(l1 * l1 - a * a, 0.0))
    bend = (pole - S) - u * float(np.dot(pole - S, u))
    nb = float(np.linalg.norm(bend))
    bend = bend / nb if nb > 1e-9 else _unit(np.cross(u, UP), (1, 0, 0))
    return S + u * a + bend * h, S + u * dist


def _arm_clear(S, H, pole, hips, head, l1, l2, r, out_dir, back=None, floor=None, back_room=0.0):
    """Keep the whole arm out of the torso: the forearm (elbow to wrist) stays at least r
    from the hips-head line and the elbow and wrist do not go behind the back (more than a
    few cm behind the chest plane, `back` is the unit back normal, None to skip). The wrist
    stays within reach. floor: lowest height for the pole (the floor itself is left to the
    solver). back_room: extra depth allowed behind the back (grows smoothly as the body
    turns onto its back, so the limit never switches off in one frame). Returns (wrist
    target, pole point)."""
    H = np.asarray(H, float).copy()
    pole = np.asarray(pole, float).copy()
    reach = 0.985 * (l1 + l2)
    for _ in range(4):
        v = H - S
        n = float(np.linalg.norm(v))
        if n > reach:
            H = S + v * (reach / n)
        E, W_ = _elbow(S, H, pole, l1, l2)
        moved = False
        # forearm against the torso line, then the upper arm's outer half
        for p0, p1 in ((E, W_), ((S + E) * 0.5, E)):
            w, q = _seg_closest(p0, p1, hips, head)
            off = w - q
            dist = float(np.linalg.norm(off))
            if dist >= r:
                continue
            ab = head - hips
            ab2 = max(float(ab @ ab), 1e-9)
            perp = off - ab * float(off @ ab) / ab2
            side = out_dir - ab * float(out_dir @ ab) / ab2
            dirn = (perp / max(float(np.linalg.norm(perp)), 1e-9)
                    + 0.7 * side / max(float(np.linalg.norm(side)), 1e-9))
            if floor is not None:   # near the floor: push out sideways or up, never down
                dirn[2] = max(dirn[2], 0.0)
            dirn /= max(float(np.linalg.norm(dirn)), 1e-9)
            push = dirn * (r - dist + 0.005 * r)
            E, W_ = E + push, W_ + push
            moved = True
        if back is not None:
            c = (hips + 2 * head) / 3.0
            for X in (E, W_):
                b = float(np.dot(X - c, back)) - 0.06 * r / 0.2 - back_room
                if b > 0.0:
                    E, W_ = E - back * b, W_ - back * b
                    moved = True
                    break
        if not moved:
            break
        H = W_
        mid = (S + H) * 0.5
        pole = E + _unit(E - mid, out_dir) * 0.3 * (l1 + l2)
        if floor is not None:       # the elbow is aimed out, never into the floor
            pole[2] = max(pole[2], floor)
    v = H - S
    n = float(np.linalg.norm(v))
    if n > reach:
        H = S + v * (reach / n)
    if floor is not None:
        H[2] = max(H[2], floor)
    return H, pole


def _turn_limited(a, b, amax):
    """Unit vector a turned toward unit vector b by at most amax."""
    ang = math.acos(float(np.clip(a @ b, -1.0, 1.0)))
    if ang <= amax:
        return b
    ax = np.cross(a, b)
    if float(np.linalg.norm(ax)) < 1e-9:
        return b
    return _rot(ax / float(np.linalg.norm(ax)), amax) @ a


def _elbow_angle(d, l1, l2):
    """Elbow bend (0 = straight) for shoulder-wrist distance d."""
    c = (l1 * l1 + l2 * l2 - d * d) / (2 * l1 * l2)
    return math.pi - math.acos(min(max(c, -1.0), 1.0))


def _elbow_dist(bend, l1, l2):
    return math.sqrt(max(l1 * l1 + l2 * l2 + 2 * l1 * l2 * math.cos(bend), 0.0))


def _smooth_arms(out, pol, rot_tr, frames, t0, fps, k, reach, B, hips, mode, l1=None, l2=None,
                 skip=()):
    """Hands and elbows move smoothly against the chest: the per-frame torso and back pushes
    could move a hand 10-20 cm in one frame, and the shoulder snapped 28-45 degrees.
    First a Gaussian over about 0.1 s in the chest frame from the reaction start on (the
    frames before stay as they are and blend the start in); then the hand and the upper arm
    (shoulder to elbow, what a rig reads as the shoulder angle) turn around the shoulder no
    faster than about 540 degrees a second."""
    i0 = int(np.searchsorted(frames, t0))
    n = len(frames)
    if i0 >= n - 1:
        return
    sig = max(1.0, 1.5 * fps / 30.0)
    rad = int(math.ceil(2.5 * sig))
    w = np.exp(-0.5 * (np.arange(-rad, rad + 1) / sig) ** 2)
    ch = out["chest"]
    amax = math.radians(18.0) * 30.0 / fps
    for h in ("hand_L", "hand_R"):
        if h in skip:          # a hanging arm moves rigidly with the body, already smooth
            continue
        limb = "arm_" + h[-1]
        for X in (out.get(h), pol.get(limb)):
            if X is None:
                continue
            loc = np.einsum("nji,nj->ni", rot_tr, X - ch)        # R^T (x - chest)
            sm = loc.copy()
            for i in range(i0, n):
                idx = np.clip(np.arange(i - rad, i + rad + 1), 0, n - 1)
                sm[i] = (loc[idx] * w[:, None]).sum(0) / w.sum()
            X[i0:] = ch[i0:] + np.einsum("nij,nj->ni", rot_tr[i0:], sm[i0:])
        if h not in out:
            continue
        sh = "shoulder_" + h[-1]
        S_ = np.array([(out["hips"][i] + rot_tr[i] @ (B[sh] - hips)) if sh in B else ch[i]
                       for i in range(n)])
        prev = None
        prev_el = None
        for i in range(max(i0 - 1, 0), n):
            v = rot_tr[i].T @ (out[h][i] - S_[i])
            d = float(np.linalg.norm(v))
            if d < 1e-9:
                continue
            u = v / d
            if prev is not None and i >= i0:
                u = _turn_limited(prev, u, amax)
            prev = u
            d = min(d, 0.985 * reach)
            if l1 and l2:
                # 0.11: the elbow opens and closes no faster than the shoulder turns (the
                # shoulder coming down to a hand already on the floor straightened the arm
                # 45-50 degrees in one frame)
                el = _elbow_angle(d, l1, l2)
                if prev_el is not None and i >= i0:
                    el = min(max(el, prev_el - amax), prev_el + amax)
                    d = _elbow_dist(el, l1, l2)
                prev_el = el
            out[h][i] = S_[i] + rot_tr[i] @ (u * d)
            if mode == "fall":
                out[h][i][2] = max(out[h][i][2], 0.04 * k)
        if limb not in pol or not (l1 and l2):
            continue
        prev = None
        for i in range(max(i0 - 1, 0), n):
            S, H = S_[i], out[h][i]
            E, _ = _elbow(S, H, pol[limb][i], l1, l2)
            d_loc = rot_tr[i].T @ _unit(E - S)
            if prev is not None and i >= i0:
                lim = _turn_limited(prev, d_loc, amax)
                if float(lim @ d_loc) < 1.0 - 1e-9:
                    # the elbow back on its circle, nearest the limited direction
                    v = H - S
                    dist = float(np.linalg.norm(v))
                    u = v / dist if dist > 1e-9 else np.array([0.0, 0.0, -1.0])
                    dc = min(max(dist, abs(l1 - l2) + 1e-4), l1 + l2 - 1e-4)
                    a_ = (l1 * l1 - l2 * l2 + dc * dc) / (2 * dc)
                    hh = math.sqrt(max(l1 * l1 - a_ * a_, 0.0))
                    c = S + u * a_
                    T = S + (rot_tr[i] @ lim) * l1
                    bend = (T - c) - u * float((T - c) @ u)
                    if float(np.linalg.norm(bend)) > 1e-9 and hh > 1e-6:
                        bend = bend / float(np.linalg.norm(bend))
                        E = c + bend * hh
                        pol[limb][i] = E + bend * 0.3 * (l1 + l2)
                        d_loc = rot_tr[i].T @ _unit(E - S)
            prev = d_loc
        _bend_turn_limited(out[h], pol[limb], S_, rot_tr, i0, n, amax, l1, l2, 0.15 * fps)
        if mode == "fall":
            _elbow_lift(out[h], pol[limb], S_, i0, n, l1, l2, k, fps)
            _bend_turn_limited(out[h], pol[limb], S_, rot_tr, i0, n, amax, l1, l2, 0.15 * fps)
            for i in range(i0, n):
                pol[limb][i][2] = max(pol[limb][i][2], 0.03 * k)


BEND_TURN_ON = True      # 0.13: _bend_turn_limited on (a switch for comparisons)
FALL_SPINE_DEG = 8.0     # 0.13: a fall's lower back bends at most this far past its pose at the hit
BEND_STRAIGHT = (0.03, 0.15)   # 0.13: elbow circle radius / arm length: straight below, free side above


def _bend_turn_limited(H, pole, S_, rot_tr, i0, n, amax, l1, l2, onset=3.0):
    """0.13: the side the elbow points to, about the shoulder-wrist line, turns no faster than
    the shoulder does. A nearly straight arm's elbow barely moves when that side flips, so the
    elbow limits above let it through, but the upper arm rolls with it: the fall reaction's
    first frame rolled a hanging arm 30-80 degrees against the frame before. A straight arm
    has no side of its own, so it keeps the side it had and turns a quarter as fast, and over
    the first `onset` frames the limit grows from 30 percent (the reaction eases in)."""
    if not BEND_TURN_ON:
        return
    reach = l1 + l2
    prev = None
    for i in range(max(i0 - 1, 0), n):
        S = S_[i]
        u = _unit(H[i] - S)
        v = pole[i] - S
        b = v - u * float(v @ u)
        nb = float(np.linalg.norm(b))
        if nb < 1e-9:
            if prev is not None:
                b = rot_tr[i] @ prev
                b = b - u * float(b @ u)
                nb = float(np.linalg.norm(b))
            if nb < 1e-9:
                continue
            pole[i] = S + u * float(v @ u) + b / nb * max(0.3 * reach, 1e-3)
            prev = rot_tr[i].T @ (b / nb)
            continue
        b_loc = rot_tr[i].T @ (b / nb)
        if prev is not None and i >= i0:
            ul = rot_tr[i].T @ u
            pv = prev - ul * float(prev @ ul)
            if float(np.linalg.norm(pv)) > 1e-9:
                pv = pv / float(np.linalg.norm(pv))
                ang = math.atan2(float(np.cross(pv, b_loc) @ ul), float(pv @ b_loc))
                d = min(float(np.linalg.norm(H[i] - S)), reach)
                a_ = (l1 * l1 - l2 * l2 + d * d) / (2 * max(d, 1e-9))
                rel_h = math.sqrt(max(l1 * l1 - a_ * a_, 0.0)) / reach
                t = min(max((rel_h - BEND_STRAIGHT[0]) / (BEND_STRAIGHT[1] - BEND_STRAIGHT[0]), 0.0), 1.0)
                lim = amax * (0.25 + 0.75 * t * t * (3.0 - 2.0 * t))
                lim *= 0.3 + 0.7 * min(1.0, (i - i0 + 1) / max(3.0, onset))
                if abs(ang) > lim:
                    b_loc = _rot(ul, math.copysign(lim, ang)) @ pv
                    pole[i] = S + u * float(v @ u) + (rot_tr[i] @ b_loc) * max(nb, 0.3 * reach)
        prev = b_loc


SOFT_ARMS = 0.92         # 0.11: fall docs: arms straighten gradually from this share of their length
ELBOW_LIFT = 0.0         # 0.11: a lying body's elbow stays this far (x leg scale) above the floor
ELBOW_TURN_DEG = 12.0    # and its bend plane turns for it no faster than this per frame at 30 fps


def _elbow_lift(H_, pol_, S_, i0, n, l1, l2, k, fps):
    """0.11: the elbow is turned up out of the floor in the plan, over several frames, before
    the shoulder comes down to it. Before, the elbow kept its bend plane until the shoulder
    lay on the floor; the solver then turned it up in one frame (the shoulder jumped 60-100
    degrees and the hand with it). The turn about the shoulder-wrist line that keeps the
    elbow ELBOW_LIFT above the floor is found for each frame (the shoulder counted at the
    floor at least), then spread so it never changes by more than ELBOW_TURN_DEG a frame:
    it starts early and ends late instead of jumping. The wrist does not move."""
    if ELBOW_LIFT <= 0.0:
        return
    emin = ELBOW_LIFT * k
    rate = math.radians(ELBOW_TURN_DEG) * 30.0 / fps
    need = np.zeros(n)
    circ = [None] * n
    for i in range(i0, n):
        S = np.array(S_[i], float)
        S[2] = max(S[2], 0.0)
        H = np.asarray(H_[i], float)
        v = H - S
        dist = float(np.linalg.norm(v))
        if dist < 1e-9:
            continue
        u = v / dist
        dc = min(max(dist, abs(l1 - l2) + 1e-4), l1 + l2 - 1e-4)
        a_ = (l1 * l1 - l2 * l2 + dc * dc) / (2 * dc)
        hh = math.sqrt(max(l1 * l1 - a_ * a_, 0.0))
        b0 = (pol_[i] - S) - u * float((pol_[i] - S) @ u)
        nb = float(np.linalg.norm(b0))
        if nb < 1e-9 or hh < 1e-6:
            continue
        b0 = b0 / nb
        b1 = np.cross(u, b0)
        c = S + u * a_
        circ[i] = (c, hh, b0, b1)
        if c[2] + hh * b0[2] >= emin:
            continue
        R = math.hypot(b0[2], b1[2])
        if hh * R < 1e-6:
            continue
        psi = math.atan2(b1[2], b0[2])
        cth = (emin - c[2]) / (hh * R)
        if cth >= 1.0:
            phi = psi            # cannot reach the height: as high as it goes
        else:
            dl = math.acos(max(cth, -1.0))
            cands = [math.remainder(psi - dl, 2 * math.pi), math.remainder(psi + dl, 2 * math.pi)]
            phi = min(cands, key=abs)
        need[i] = phi
    if not np.any(need):
        return
    idx = np.arange(n)
    phi = np.zeros(n)
    for sgn in (1.0, -1.0):
        p = np.maximum(sgn * need, 0.0)
        nz = np.nonzero(p)[0]
        if not len(nz):
            continue
        env = np.max(p[nz][None, :] - rate * np.abs(idx[:, None] - nz[None, :]), axis=1)
        phi += sgn * np.maximum(env, 0.0)
    for i in range(i0, n):
        if circ[i] is None or abs(phi[i]) < 1e-6:
            continue
        c, hh, b0, b1 = circ[i]
        bend = math.cos(phi[i]) * b0 + math.sin(phi[i]) * b1
        E = c + bend * hh
        pol_[i] = E + bend * 0.3 * (l1 + l2)


def _smooth(s):
    s = np.clip(s, 0.0, 1.0)
    return s * s * (3 - 2 * s)


def _osc(t, w0, wn, zeta):
    """Damped response to an initial angular velocity w0 (rad/s)."""
    if t <= 0:
        return 0.0
    wd = wn * math.sqrt(1 - zeta * zeta)
    return w0 / wd * math.exp(-zeta * wn * t) * math.sin(wd * t)


def _leg_length(doc, key=None):
    L = (doc.get("rig") or {}).get("leg_length")
    if L:
        return float(L)
    if key and "hips" in key["p"]:
        return float(key["p"]["hips"][2]) / 0.95
    return 0.9


def _head_of(p, L):
    """Head point: given, or above the chest along the spine."""
    if "head" in p:
        return np.asarray(p["head"], float)
    h, c = np.asarray(p["hips"], float), np.asarray(p["chest"], float)
    return c + _unit(c - h, (0, 0, 1)) * 0.26 * L / 0.9


def find_event(doc, event=None):
    if isinstance(event, dict):
        return event
    evs = [e for e in doc.get("events") or [] if e.get("type") in ("impact", "hit")]
    if isinstance(event, int):
        evs = [e for e in evs if e["frame"] == event] or evs
    if not evs:
        raise ValueError("attacker has no impact event (events: [{frame, type: 'impact', ...}])")
    return evs[0]


def body_point(key, part, leg_length=0.9):
    """World position of a named body part on a pose ({"p": ...})."""
    p = key["p"]
    L = leg_length
    h, c = np.asarray(p["hips"], float), np.asarray(p["chest"], float)
    if part == "hips":
        return h
    if part == "belly":
        return h + 0.45 * (c - h)
    if part == "chest":
        return c
    if part == "head":
        return _head_of(p, L)
    if part in ("shoulder_L", "shoulder_R"):
        side = 1 if part.endswith("L") else -1
        lat = _lateral(key)
        return c + lat * side * 0.17 * L / 0.9 + (c - h) * 0.35
    if part in ("leg_L", "leg_R"):
        f = np.asarray(p["foot_" + part[-1]], float)
        return h + 0.45 * (f - h)
    raise ValueError(f"unknown body part {part!r} (use {', '.join(PARTS)})")


def _lateral(key):
    """Unit vector to the character's left, from the feet or hands."""
    p = key["p"]
    for a, b in (("foot_L", "foot_R"), ("hand_L", "hand_R")):
        if a in p and b in p:
            v = _flat(np.asarray(p[a]) - np.asarray(p[b]))
            if np.linalg.norm(v) > 0.05:
                return _unit(v)
    return np.array([1.0, 0.0, 0.0])


def _part_of(event):
    t = str(event.get("target", "chest"))
    part = t.split(":")[-1]
    return part if part in PARTS else "chest"


# ------------------------------------------------------------------ impulse

def weapon_velocity(attacker, event):
    """Velocity (m/s) of the striking point just before the impact frame:
    the fastest of the last 5 frames (at the impact frame itself a thrust
    is already at full reach and nearly stopped)."""
    if event.get("velocity"):
        return np.asarray(event["velocity"], float)
    f = int(event["frame"])
    pt = event.get("point", "hand_R")
    fps = float(attacker.get("fps", 30))
    a, _ = aj.frame_range(attacker)
    frames = list(range(max(a, f - 6), f + 1))
    dense = aj.evaluate(attacker, frames)
    if pt not in dense["p"]:
        raise ValueError(f"attacker has no point {pt!r}")
    p = dense["p"][pt]
    if len(p) < 2:
        raise ValueError("need frames before the impact to read the weapon speed")
    v = np.diff(p, axis=0) * fps
    return v[int(np.argmax(np.linalg.norm(v[-5:], axis=1))) + max(0, len(v) - 5)]


def weapon_tip(attacker, event, v):
    """Where the weapon touches: the striking point plus the weapon length
    along the strike (props.weapon.length, 0 = the hand itself)."""
    f = int(event["frame"])
    pt = event.get("point", "hand_R")
    hand = aj.evaluate(attacker, [f])["p"][pt][0]
    w = (attacker.get("props") or {}).get("weapon") or {}
    length = float(event.get("reach", w.get("length", 0.0)) if pt.startswith("hand") else 0.0)
    return hand + _unit(v) * length


def impulse(attacker, event=None, victim_mass=80.0, gain=1.0):
    ev = find_event(attacker, event)
    v = weapon_velocity(attacker, ev)
    kind = ev.get("kind", "thrust")
    preset = KINDS.get(kind, KINDS["thrust"])
    # Kimodo and other generated clips often bring the hand in slowly (0.4 m/s), which
    # could not move anyone. "speed" in the event sets the speed outright; otherwise a
    # strike slower than half the kind's typical speed is raised to the typical speed
    # (direction kept) and reported. "auto_speed": false keeps the animation's speed.
    measured = float(np.linalg.norm(v))
    raised = None
    if ev.get("speed"):
        v = _unit(v, (0, -1, 0)) * float(ev["speed"])
        raised = measured
    elif ev.get("auto_speed", True) and measured < SLOW * preset["speed"]:
        v = _unit(v, (0, -1, 0)) * preset["speed"]
        raised = measured
    w = (attacker.get("props") or {}).get("weapon") or {}
    m_w = float(w.get("mass", 1.0)) if str(ev.get("point", "hand_R")).startswith("hand") else 0.0
    m_eff = float(ev.get("effective_mass", m_w + preset["body"]))
    e = float(ev.get("restitution", preset["e"]))
    M = float(victim_mass)
    J = m_eff * M / (m_eff + M) * (1 + e) * v * float(ev.get("gain", gain))
    return {"event": ev, "kind": kind, "weapon_velocity": v, "speed": float(np.linalg.norm(v)),
            "effective_mass": m_eff, "restitution": e, "impulse": J,
            "impulse_Ns": float(np.linalg.norm(J)), "dv": J / M, "speed_from": raised}


# ------------------------------------------------------------------ placing

def place_victim(attacker, pose, event=None, part=None, library=None, leg_length=None,
                 frames=None, name="victim"):
    """Victim doc standing so that its body part meets the weapon tip at
    the impact frame, facing the strike. pose: a pose name from library,
    or a root-space pose {"p": ..., "pole": ...}."""
    ev = find_event(attacker, event)
    part = part or _part_of(ev)
    lib = aj.load(library) if library is not None else None
    if isinstance(pose, str):
        if lib is None:
            raise ValueError("pose given by name: pass library=")
        P = lib["poses"][pose]
        src = P.get("leg_length", lib.get("leg_length"))
    else:
        P, src = pose, pose.get("leg_length")
    scale = (leg_length / src) if (leg_length and src) else 1.0
    L = (src or 0.9) * scale
    v = weapon_velocity(attacker, ev)
    tip = weapon_tip(attacker, ev, v)
    d = _unit(_flat(v))
    heading = math.degrees(math.atan2(-d[0], d[1]))   # victim faces against the strike
    k0 = aj.pose_to_world(P, (0, 0, 0), heading, scale)
    bp = body_point(k0, part, L)
    root = np.array([tip[0] - bp[0], tip[1] - bp[1], 0.0])
    a, b = frames or aj.frame_range(attacker)
    doc = aj.new_doc(attacker.get("fps", 30), (a, b), L, name)
    for f in sorted({a, int(ev["frame"])}):
        k = {"frame": f, "label": "stance", "interp": "smooth"}
        k.update(aj.pose_to_world(P, root, heading, scale))
        doc["keys"].append(k)
    doc["contacts"] = {"foot_L": [[a, b]], "foot_R": [[a, b]]}
    return doc


# ------------------------------------------------------------------ reaction

def react(attacker, victim, event=None, gain=1.0, mode="auto", body_mass=None,
          duration=None, tol=0.01, fall_speed=None, spine_max_deg=None):
    """Victim reaction to the attacker's impact event.

    victim: a doc whose pose at the impact frame is the starting pose
    (place_victim makes one; any clip works, its motion before the
    impact is kept). Returns (victim_doc, info). The victim's frames are
    in the attacker's timeline after hit-stop insertion (see hit())."""
    ev = find_event(attacker, event)
    f = int(ev["frame"])
    hs = int(ev.get("hitstop", 0) or 0)
    fps = float(victim.get("fps", attacker.get("fps", 30)))
    M = float(body_mass or (victim.get("rig") or {}).get("mass", 80.0))
    imp = impulse(attacker, ev, M, gain)
    J, dv = imp["impulse"], imp["dv"]

    va, vb = aj.frame_range(victim)
    base_dense = aj.evaluate(victim, [f])
    B = {n: v[0].copy() for n, v in base_dense["p"].items()}
    BP = {n: v[0].copy() for n, v in base_dense["pole"].items()}
    L = _leg_length(victim, {"p": B})
    k = L / 0.9
    B["head"] = _head_of(B, L)
    part = _part_of(ev)
    hit = body_point({"p": B}, part, L)
    if ev.get("hit_point"):
        hit = np.asarray(ev["hit_point"], float)

    # ---- balance: capture point against the planted feet
    t0 = f + hs
    masks = aj.contact_masks(victim, [f])
    planted = [e for e in ("foot_L", "foot_R") if e in B and masks.get(e, [True])[0]] \
        or [e for e in ("foot_L", "foot_R") if e in B]
    com = B["hips"] + 0.05 * k * UP
    w = math.sqrt(G / max(com[2], 0.3))
    dvh = _flat(dv)
    d = _unit(dvh, _flat(J) if np.linalg.norm(_flat(J)) > 0 else (0, -1, 0))
    xi = _flat(com) + dvh / w
    pad = 0.07 * k
    pts = [(B[e] + np.array([sx, sy, 0]))[:2] for e in planted
           for sx in (-pad, pad) for sy in (-pad, pad)]
    outside = balance.distance_outside(xi[:2], balance.convex_hull(np.array(pts)))
    fall_v = fall_speed or 2.4 * math.sqrt(k)
    smax = 0.8 * L
    lat_dir = np.cross(UP, d)
    # the victim's own left and front (lat_dir is only across the push: in a hit from the
    # front it points to the victim's right, which sent the left hand across the chest)
    vleft = (_unit(_flat(B["shoulder_L"] - B["shoulder_R"]))
             if "shoulder_L" in B and "shoulder_R" in B
             and float(np.linalg.norm(_flat(B["shoulder_L"] - B["shoulder_R"]))) > 0.05 * k
             else _lateral({"p": B}))   # feet and hands are staggered in a guard
    # front from the knees (the leg poles point where the knees bend: forward), not from a
    # cross product, so a mirrored rig does not turn it backwards
    kf = [BP[lg] - (B["hips"] + B["foot_" + lg[-1]]) * 0.5 for lg in ("leg_L", "leg_R")
          if lg in BP and "foot_" + lg[-1] in B]
    kf = _flat(np.sum(kf, axis=0)) if kf else np.zeros(3)
    vfront = _unit(np.cross(vleft, UP), d)
    if float(np.linalg.norm(kf)) > 1e-6:
        vfront = vfront if float(np.dot(vfront, kf)) >= 0 else -vfront
    rig_ = victim.get("rig") or {}
    arm_len = float(rig_.get("arm_length") or 0.72 * L)
    l_up, l_fore = 0.53 * arm_len, 0.47 * arm_len
    # 0.9: in a "step" an arm hanging down nearly straight that the hit does not touch keeps
    # its shape: it swings about the shoulder with the body (no torso or back pushes, no
    # reach clamp), so the elbow neither bends nor drifts (0.8 bent it 21-26 degrees and
    # moved the elbow 5-6 cm on a walking victim)
    hang = set()
    if mode in ("step", "auto"):
        for sd in ("L", "R"):
            h_, sh_ = "hand_" + sd, "shoulder_" + sd
            if h_ not in B or sh_ not in B:
                continue
            v_ = B[h_] - B[sh_]
            dl_ = float(np.linalg.norm(v_))
            if dl_ < 1e-6 or dl_ < HANG_STRAIGHT * arm_len or -v_[2] / dl_ < HANG_DOWN:
                continue
            if part == sh_:
                continue
            ab = B[h_] - B[sh_]
            tt = float(np.clip(np.dot(hit - B[sh_], ab) / max(float(ab @ ab), 1e-9), 0, 1))
            if float(np.linalg.norm(hit - (B[sh_] + ab * tt))) < 0.12 * k:
                continue                       # the strike lands on this arm
            hang.add(h_)

    steps = []
    if mode == "auto":
        mode = "sway" if outside <= 0.02 else "step"
        if np.linalg.norm(dvh) > fall_v:
            mode = "fall"
    if mode == "step":
        com_xy = _flat(com)
        free = list(planted)
        cur = {e: B[e].copy() for e in ("foot_L", "foot_R") if e in B}
        # the foot that reaches its spot by the capture point with the
        # shortest step goes first, the other one follows if needed
        def _target(e):
            lat = float(np.dot(_flat(cur[e]) - com_xy, lat_dir))
            if abs(lat) < 0.1 * k:
                lat = math.copysign(0.1 * k, lat if lat else (1 if e.endswith("L") else -1))
            t_ = xi + lat_dir * lat + d * 0.06 * k
            t_[2] = cur[e][2]
            return t_
        order = sorted(free, key=lambda e: float(np.linalg.norm(_flat(_target(e) - cur[e]))))
        if len(order) == 1:
            order = order + [e for e in ("foot_L", "foot_R") if e in cur and e not in order]
        reached = False
        for i in range(2):
            e = order[i % len(order)]
            tgt = _target(e)
            vec = tgt - cur[e]
            dist = float(np.linalg.norm(_flat(vec)))
            if dist > smax:
                tgt = cur[e] + vec * (smax / dist)
            steps.append((e, cur[e].copy(), tgt.copy()))
            cur[e] = tgt
            if dist <= smax:
                reached = True
                break
        if not reached:
            mode, steps = "fall", []
        else:
            # the hips settle 80 % of the way to the capture point; a foot
            # left too far behind for the leg to reach follows with a step
            D_try = 0.8 * (xi - com_xy)
            hip_end = hips_base = B["hips"].copy()
            hip_end = hips_base + D_try
            moved = {e for e, _, _ in steps}
            for e in ("foot_L", "foot_R"):
                if e in cur and e not in moved and len(steps) < 2 and \
                        np.linalg.norm(hip_end - cur[e]) > 0.97 * L:
                    tgt = hip_end + 0.5 * _flat(B[e] - hips_base)
                    tgt[2] = cur[e][2]
                    steps.append((e, cur[e].copy(), tgt))
                    cur[e] = tgt
            # settle: each foot that ended away from its own place under the new hips
            # steps back to it (furthest first), so the victim stands up in its stance instead of staying
            # crouched in a stagger
            home = {e: hip_end + _flat(B[e] - hips_base) for e in cur}
            for e in home:
                home[e][2] = B[e][2]
            for far in sorted(cur, key=lambda e: -float(np.linalg.norm(_flat(cur[e] - home[e])))):
                if float(np.linalg.norm(_flat(cur[far] - home[far]))) > 0.08 * k:
                    steps.append((far, cur[far].copy(), home[far].copy()))
                    cur[far] = home[far]

    # ---- timings
    Ts = max(2, round(0.24 * fps))         # one recovery step
    Tgap = max(1, round(0.7 * Ts))         # the other foot may start before the first lands
    # step schedule: (lift, land) per step. Steps of one foot go strictly one after the other:
    # the next one lifts only after the previous one has landed (a foot cannot start a step
    # while it is still in the air, and its start is where the last step put it).
    sched = []
    last_land = {}
    for j, (e, a_, b_) in enumerate(steps):
        lift = t0 + 1 if j == 0 else sched[-1][0] + Tgap
        if e in last_land:
            lift = max(lift, last_land[e] + 1)
        # a long step takes longer: the foot's peak speed stays under ~4.5 m/s
        n = max(Ts, int(math.ceil(1.5 * float(np.linalg.norm(_flat(b_ - a_))) * fps / (4.5 * k))))
        sched.append((lift, lift + n))
        last_land[e] = lift + n
    steps_end = max((b for _, b in sched), default=t0)
    if duration is None:
        duration = {"sway": 0.8, "step": 0.9 + 0.25 * len(steps), "fall": 1.4}[mode]
    end = max(vb, t0 + round(duration * fps))
    if mode == "step" and steps:          # room to land and stand up straight
        end = max(end, steps_end + round(0.6 * fps))
    frames = np.arange(va, end + 1)

    # ---- upper-body lean from the angular impulse
    hips, chest = B["hips"], B["chest"]
    uc = hips + 0.6 * (B["head"] - hips)                      # upper-body centre
    lt = float(np.linalg.norm(B["head"] - hips)) * 1.15
    I_u = 0.55 * M * lt * lt / 12.0 + 0.55 * M * float(np.linalg.norm(uc - hips)) ** 2 * 0.25
    dL = np.cross(hit - uc, J)
    w0 = float(np.linalg.norm(dL)) / max(I_u, 1e-6)
    axis = _unit(dL, lat_dir)
    wn, zeta = 2 * math.pi * 1.4, 0.45
    max_lean = math.radians(45)
    lag_h, lag_a = 2.0 / fps, 1.0 / fps

    def lean(t):
        return float(np.clip(_osc(t, w0, wn, zeta), -max_lean, max_lean))

    # ---- centre of mass path (hips), from initial velocity dv
    if mode == "step":
        # the hips approach 80 % of the capture distance; with tau = 0.8 / w
        # the start velocity is exactly dv (no overshoot)
        D = 0.8 * dvh / w
        tau = 0.8 / w
    else:
        # sway: critically damped back to the start, peak near the capture distance
        D = np.zeros(3)
        tau = max(0.12, min(0.35, 1.0 / w))
    dip = 0.035 * k * min(float(np.linalg.norm(dvh)), 1.5)

    # after the steps the feet stand elsewhere: raise (or lower) the hips so the legs end as
    # straight as they started, instead of staying crouched on bent knees
    rise, t_rise = 0.0, 0.0
    if mode == "step" and steps:
        hf = hips + D
        need, reach = [], []
        for e in ("foot_L", "foot_R"):
            if e in B:
                ft = cur[e] if e in cur else B[e]
                d0 = float(np.linalg.norm(hips - B[e]))
                r = float(np.linalg.norm(_flat(hf - ft)))
                need.append(float(ft[2]) + math.sqrt(max(d0 * d0 - r * r, 0.0)))
                dm = 0.985 * L
                reach.append(float(ft[2]) + math.sqrt(max(dm * dm - r * r, 0.0)))
        if need:
            # as straight as the start on the straighter leg, never past reach on the other
            z_end = min(max(need), min(reach))
            rise = float(np.clip(z_end - hips[2], -0.15 * k, 0.1 * k))
        t_rise = (steps_end - t0) / fps - 0.1

    def hips_off(t):
        # x(t) = D + (A + Bv t) e^{-t/tau}:  x(0) = 0,  x'(0) = dv,  x(inf) = D
        if t <= 0:
            return np.zeros(3)
        A, Bv = -D, dvh - D / tau
        x = D + (A + Bv * t) * math.exp(-t / tau)
        x[2] = -dip * (t / 0.18) * math.exp(1 - t / 0.18)
        if rise:
            x[2] += rise * _smooth(min(1.0, max(0.0, (t - t_rise) / 0.35)))
        return x

    # ---- fall
    T_fall = 0.55 * math.sqrt(k)
    lie_h = 0.13 * k
    fall_axis = np.cross(UP, d)        # rotates up -> d
    if mode == "fall":
        slide = 0.45 * L + 0.25 * float(np.linalg.norm(dvh))
        hips_end = _flat(hips) + d * slide
        hips_end[2] = lie_h
        Rt_end = _rot(fall_axis, math.pi / 2 - 0.12)

    out = {n: np.zeros((len(frames), 3)) for n in ("hips", "chest", "head", "hand_L",
                                                   "hand_R", "foot_L", "foot_R") if n in B}
    pol = {n: np.zeros((len(frames), 3)) for n in BP}
    contacts = {e: np.zeros(len(frames), bool) for e in ("foot_L", "foot_R") if e in B}
    before = aj.evaluate(victim, [x for x in frames if x < f]) if f > va else None
    bmask = aj.contact_masks(victim, frames)

    rot_tr = np.repeat(np.eye(3)[None], len(frames), axis=0)
    head_rel = 0.0
    for i, fr in enumerate(frames):
        if fr < f:
            for n in out:
                if n in before["p"]:
                    out[n][i] = before["p"][n][i]
                elif n == "head":
                    out[n][i] = _head_of({k_: v[i] for k_, v in before["p"].items()}, L)
            for n in pol:
                pol[n][i] = before["pole"][n][i] if n in before["pole"] else BP[n]
            for e in contacts:
                contacts[e][i] = bool(bmask.get(e, np.ones(len(frames), bool))[i])
            continue
        t = (fr - t0) / fps
        P = {n: B[n].copy() for n in out}
        Rarm = np.eye(3)
        Rleg = np.eye(3)
        feet_planted = {e: True for e in contacts}
        if mode in ("sway", "step"):
            off = hips_off(t)
            Rt = _rot(axis, lean(t))
            Ra = _rot(axis, 1.2 * lean(t - lag_a))
            hp = hips + off
            P["hips"] = hp
            P["chest"] = hp + Rt @ (chest - hips)
            # the head lags and overshoots the chest a little, but only up to HEAD_MAX against
            # it, and it comes back with the chest (0.6 let it follow 1.3 x the lean, and the
            # neck bent 60-75 degrees in a "step")
            # 0.8: the head turns about the neck (about 2/3 of the way from the chest to the
            # head), not about the chest: turned about the chest, 15 degrees there were 40-45
            # at a rig's neck joint. The lag eases in (soft limit) and turns no faster than
            # HEAD_RATE, so the impact frame has no neck jerk (0.7: 22 degrees in one frame).
            raw = 1.3 * lean(t - lag_h) - lean(t)
            raw = HEAD_MAX * math.tanh(raw / HEAD_MAX)
            rmax = HEAD_RATE / fps
            head_rel = head_rel + float(np.clip(raw - head_rel, -rmax, rmax))
            nk = chest + NECK_AT * (B["head"] - chest)
            P["head"] = P["chest"] + Rt @ ((nk - chest) + _rot(axis, head_rel) @ (B["head"] - nk))
            for h in ("hand_L", "hand_R"):
                if h in B:
                    if h in hang and mode == "step":
                        sh_ = "shoulder_" + h[-1]
                        P[h] = hp + Rt @ (B[h] - hips)
                    else:
                        P[h] = hp + Ra @ (B[h] - hips)
            Rarm = Ra
            done_foot = set()
            for j, (e, s0, s1) in enumerate(steps):
                if e in done_foot:
                    continue
                lift, land = sched[j]
                if fr <= lift:
                    pos = s0               # waits where its previous step put it
                    done_foot.add(e)
                elif fr >= land:
                    pos = s1               # a later step of this foot may still move it
                else:
                    s = (fr - lift) / (land - lift)
                    pos = s0 + (s1 - s0) * _smooth(s)
                    pos = pos + UP * 0.09 * k * math.sin(math.pi * s)
                    feet_planted[e] = False
                    done_foot.add(e)
                P[e] = pos
        else:  # fall
            s = np.clip(t / T_fall, 0.0, 1.0)
            if t <= 0:
                s = 0.0
            # hips: initial velocity along d, ease out at the ground
            v0 = float(np.linalg.norm(dvh))
            dist = float(np.dot(hips_end - _flat(hips), d))
            # cubic Hermite on [0, T]: x(0)=0, x'(0)=v0, x(T)=dist, x'(T)=0
            h10 = s**3 - 2 * s**2 + s
            h01 = -2 * s**3 + 3 * s**2
            x = h10 * v0 * T_fall + h01 * dist
            z = hips[2] + (lie_h - hips[2]) * s * s
            hp = _flat(hips) + d * x
            hp[2] = z
            ang = (math.pi / 2 - 0.12) * _smooth(min(1.0, s * 1.15))
            Rt = _rot(fall_axis, ang)
            Rh = _rot(fall_axis, (math.pi / 2 - 0.05) * _smooth(min(1.0, max(0.0, s * 1.15 - 0.08))))
            P["hips"] = hp
            P["chest"] = hp + Rt @ (chest - hips)
            P["head"] = P["chest"] + Rh @ (B["head"] - chest)
            # where the hands end on the floor: beside the chest on the victim's own side.
            # Lying on its side (its left/right now points up or down) both hands go in front
            # of the chest, the lower one nearer the head, so neither crosses the torso.
            spine_e = _unit(_flat(hips_end + Rt_end @ (B["head"] - hips) - hips_end), d)
            for h in ("hand_L", "hand_R"):
                if h in B:
                    side = 1 if h.endswith("L") else -1
                    own = Rt_end @ (vleft * side)
                    fl = _flat(own)
                    chest_e = hips_end + Rt_end @ (chest - hips)
                    if float(np.linalg.norm(fl)) > 0.5:
                        out_e = _unit(fl)
                        lie = chest_e + out_e * 0.42 * k - spine_e * 0.05 * k
                    else:
                        out_e = _unit(_flat(Rt_end @ vfront), vfront)
                        lie = chest_e + out_e * 0.3 * k + spine_e * (0.12 if own[2] < 0 else -0.12) * k
                    lie[2] = 0.05 * k
                    sa = _smooth(min(1.0, max(0.0, s * 1.2 - 0.1)))
                    start = hp + Rt @ (B[h] - hips)
                    pos = start + (lie - start) * sa
                    pos = pos + UP * 0.25 * k * math.sin(math.pi * sa) * (1 - s)
                    pos = pos + out_e * 0.18 * k * math.sin(math.pi * sa)  # round the body
                    pos[2] = max(pos[2], 0.04 * k)
                    P[h] = pos
            Rarm = Rt
            Rleg = Rt
            for e in ("foot_L", "foot_R"):
                if e not in B:
                    continue
                side = 1 if e.endswith("L") else -1
                # on the victim's own side (lat_dir points to its right in a hit from the
                # front, which crossed the legs from mid-fall to the end)
                # keep the order the feet had across the push at the hit; with the feet
                # in line along it (a side-on guard) go by the body's own left
                fo = (float(np.dot(B["foot_L"] - B["foot_R"], lat_dir))
                      if "foot_L" in B and "foot_R" in B else 0.0)
                fl = _flat(Rt_end @ vleft)
                if abs(fo) > 0.05 * k:
                    own = lat_dir * (1.0 if fo > 0 else -1.0)
                elif float(np.linalg.norm(fl)) > 0.3:
                    own = _unit(fl)
                else:   # lying on its side: spread across the body, keep the order
                    own = lat_dir * (1.0 if float(np.dot(vleft, lat_dir)) >= 0 else -1.0)
                lie = hips_end - d * 0.85 * L + own * side * 0.14 * k
                lie[2] = 0.07 * k
                sl = np.clip((s - 0.12) / 0.88, 0.0, 1.0)
                pos = B[e] + (lie - B[e]) * _smooth(sl)
                pos = pos + UP * 0.3 * k * math.sin(math.pi * sl)
                P[e] = pos
                feet_planted[e] = sl <= 0.0
        # hands (and the elbows' poles) stay out of the torso: a hand travelling from the
        # guard to the floor beside the body must go round the chest, not through it
        Rtr = Rt
        rot_tr[i] = Rtr
        raw_h = {h: P[h].copy() for h in ("hand_L", "hand_R") if h in P}
        raw_pole = {}
        hang_now = hang if mode == "step" else set()
        for h in ("hand_L", "hand_R"):
            if h in P and fr >= t0 and h not in hang_now:
                side = 1 if h.endswith("L") else -1
                P[h] = _outside_torso(P[h], P["hips"], P["head"], 0.2 * k, Rtr @ (vleft * side))
                if mode == "fall":
                    P[h][2] = max(P[h][2], 0.04 * k)
        for limb, pv in BP.items():
            if limb.startswith("arm") and "hand_" + limb[-1] in hang_now:
                # the elbow keeps its place on the hanging arm (turns with it about the shoulder)
                sh_ = "shoulder_" + limb[-1]
                pol[limb][i] = P["hips"] + Rt @ (pv - hips)
                raw_pole[limb] = pol[limb][i].copy()
            elif limb.startswith("arm"):
                h = "hand_" + limb[-1]
                mid0_ = (B["chest"] + B[h]) * 0.5 if h in B else B["chest"]
                mid1_ = (P["chest"] + P[h]) * 0.5 if h in P else P["chest"]
                pol[limb][i] = mid1_ + Rarm @ (pv - mid0_)
                raw_pole[limb] = pol[limb][i].copy()
                if fr >= t0:
                    side = 1 if limb.endswith("L") else -1
                    od = Rtr @ (vleft * side)
                    pol[limb][i] = _outside_torso(pol[limb][i], P["hips"], P["head"], 0.35 * k, od)
                    sh = "shoulder_" + limb[-1]
                    if h in P:
                        S = (P["hips"] + Rtr @ (B[sh] - hips) if sh in B
                             else P["chest"] + Rtr @ (vleft * side) * 0.18 * k)
                        back = -(Rtr @ vfront)
                        # lying on the back the floor is behind it, so the hands lie a little
                        # behind the back line there; the room grows with the turn (0.7 switched
                        # the limit off at once and the shoulder snapped 28-45 degrees)
                        room = 0.25 * k * float(_smooth((-back[2] - 0.2) / 0.6))
                        P[h], pol[limb][i] = _arm_clear(
                            S, P[h], pol[limb][i], P["hips"], P["head"], l_up, l_fore,
                            0.17 * k, od, back, 0.03 * k if mode == "fall" else None, room)
            else:
                ft = "foot_" + limb[-1]
                mid0_ = (B["hips"] + B[ft]) * 0.5
                mid1_ = (P["hips"] + P[ft]) * 0.5
                pol[limb][i] = mid1_ + Rleg @ (pv - mid0_)
        # the torso and back pushes come in over the first frames of the reaction, not at
        # once (a guard pose has its hands and elbows near the chest)
        if fr >= t0:
            ramp = float(_smooth((fr - t0 + 1) / max(3.0, 0.15 * fps)))
            if ramp < 1.0:
                for h, v in raw_h.items():
                    P[h] = v + (P[h] - v) * ramp
                for limb, v in raw_pole.items():
                    pol[limb][i] = v + (pol[limb][i] - v) * ramp
        for n in out:
            out[n][i] = P[n]
        for e in contacts:
            contacts[e][i] = feet_planted[e] and (fr < t0 + 1 or mode != "fall" or
                                                  float(P[e][2]) < B[e][2] + 0.005)

    _smooth_arms(out, pol, rot_tr, frames, t0, fps, k, l_up + l_fore, B, hips, mode, l_up, l_fore,
                 skip=hang if mode == "step" else ())

    stretch = max((float((np.linalg.norm(out["hips"] - out[e], axis=1) / L).max())
                   for e in ("foot_L", "foot_R") if e in out), default=0.0)

    # ---- back to a doc: one key per frame, then pick keys
    dense = {"frames": frames.astype(float), "p": out, "q": {}, "pole": pol}
    doc = copy.deepcopy(victim)
    doc["frame_range"] = [int(frames[0]), int(frames[-1])]
    doc["keys"] = [aj.key_from_dense(dense, i) for i in range(len(frames))]
    doc["contacts"] = {e: [[int(frames[a]), int(frames[b])] for a, b in aj._runs(m)]
                       for e, m in contacts.items() if m.any()}
    info_ev = {"frame": f, "type": "hit_received", "point": part,
               "impulse": [round(float(x), 2) for x in J],
               "dv": [round(float(x), 3) for x in dv], "hitstop": hs, "reaction": mode}
    doc["events"] = [e for e in doc.get("events") or []
                     if e.get("type") not in ("hit_received", "reaction", "ground")]
    doc["events"] += [info_ev, {"frame": int(t0), "type": "reaction"}]
    if mode == "fall":
        doc["events"].append({"frame": int(t0 + round(T_fall * fps)), "type": "ground"})
    for j, (e, _, _) in enumerate(steps):
        doc["events"].append({"frame": int(sched[j][1]), "type": "step", "point": e})
    doc.setdefault("rig", {})["leg_length"] = round(L, 4)
    # the reaction leans the chest -> head line: on import the chest bone turns with it so
    # the neck keeps its own bend (animio.apply_pose); other docs keep the chest as it is
    doc["chest_follows_head"] = True
    if mode == "fall":
        # 0.10: the pelvis (and the feet) turn with the falling torso, 80 % of its turn, on
        # import; the spine takes the rest. Before, the pelvis stayed upright and the lower
        # back alone bent 95-110 degrees.
        # 0.13: and the lower back takes at most FALL_SPINE_DEG of it
        # 0.14: spine_max_deg per call; 90 or more is the 0.12 behaviour (no cap)
        cap = FALL_SPINE_DEG if spine_max_deg is None else float(spine_max_deg)
        doc["follow_torso"] = {"from": int(t0), "share": 0.8}
        if cap < 90.0:
            doc["follow_torso"]["spine_max_deg"] = cap
        # 0.11: the arms straighten gradually near full reach (no elbow snap when the body
        # lands and the shoulder moves a few cm against a hand on the floor)
        doc["soft_arms"] = {"from": int(t0), "share": SOFT_ARMS, "ramp": max(3, int(round(0.2 * fps)))}
    else:
        doc.pop("follow_torso", None)
        doc.pop("soft_arms", None)
    if mode == "step" and hang:
        # on import these arms keep the shape they had at the hit (FK, no IK): the points
        # above say where the hands go with the body, the elbow bend is not touched
        doc["hold_limbs"] = {h: int(f) for h in sorted(hang)}
    else:
        doc.pop("hold_limbs", None)
    doc["rig"]["mass"] = M
    labels = {f: "hit", int(t0): "reaction"}
    for k_ in doc["keys"]:
        if k_["frame"] in labels:
            k_["label"] = labels[k_["frame"]]
    doc, rinfo = aj.reduce_keys(doc, tol=tol, peaks=False)
    info = {
        "mode": mode, "kind": imp["kind"], "weapon_speed_ms": round(imp["speed"], 2),
        "weapon_speed_animated_ms": (round(imp["speed_from"], 2)
                                     if imp["speed_from"] is not None else None),
        "effective_mass_kg": round(imp["effective_mass"], 2),
        "impulse_Ns": round(imp["impulse_Ns"], 1), "dv_ms": round(float(np.linalg.norm(dv)), 3),
        "capture_point_outside_m": round(float(outside), 3),
        "lean_peak_deg": round(math.degrees(max(abs(lean(x / fps)) for x in range(0, int(fps)))), 1)
        if mode != "fall" else 90.0,
        "steps": [{"foot": e, "length_m": round(float(np.linalg.norm(_flat(b - a))), 3)}
                  for e, a, b in steps],
        "leg_stretch_max": round(stretch, 3),   # hips-to-foot / leg length; >1 = IK cannot reach
        "hit_part": part, "hanging_arms_kept": sorted(hang) if mode == "step" else [],
        "hitstop": hs, "reaction_start": int(t0),
        "keys": rinfo["keys"], "max_error_m": round(rinfo["max_error_m"], 4),
    }
    return doc, info


FLINCH_MAX = math.radians(30)   # 0.12 additive flinch: upper-body lean cap
FLINCH_ARM = math.radians(20)   # the arms' lag against the chest


def _lateral_body(key):
    """0.13: to the character's left from the shoulders (a walking stride skews the feet)."""
    p = key["p"]
    if "shoulder_L" in p and "shoulder_R" in p:
        v = _flat(np.asarray(p["shoulder_L"]) - np.asarray(p["shoulder_R"]))
        if np.linalg.norm(v) > 0.05:
            return _unit(v)
    return _lateral(key)


def facing(key):
    """Unit horizontal vector the character faces (from the shoulders, feet or hands)."""
    return _unit(np.cross(_lateral_body(key), UP), (0, 1, 0))


def push_direction(key, direction=None, yaw_deg=0.0, toward=None):
    """0.13: the horizontal direction of a push. direction: a world vector, or None for
    straight back from the character's facing (a blow from in front). toward="out_L" /
    "out_R": to the character's own left / right. yaw_deg turns it about the vertical."""
    if direction is not None:
        d = _unit(_flat(np.asarray(direction, float)), (0, -1, 0))
    else:
        d = -facing(key)
    if yaw_deg:
        d = _rot(UP, math.radians(float(yaw_deg))) @ d
    return _unit(d)


def flinch(attacker, victim, event=None, gain=1.0, body_mass=None, duration=1.0, push=None):
    """0.12: an additive flinch for a victim that keeps its own motion (a death or any
    clip of its own): only the upper body turns about the axis of the angular impulse,
    as a damped oscillation that fades to nothing, and the feet and hips are not
    touched, so nothing slides and the clip goes on as it was. The curves are
    relative to the victim's own pose and start at the reaction frame t0 = hit + hit-stop.

    victim: a doc with the victim's pose at the hit frame (only that frame is read).
    Returns a dict: frame, hitstop, t0, fps, axis (world, unit), and per frame from t0
    the angles in radians: lean (the chest against the hips), head (the head against
    the chest) and arm (the upper arms against the chest); plus info."""
    if push is None:
        ev = find_event(attacker, event)
    else:   # 0.13: no attacker clip, a push given outright (presets, batch runs)
        ev = {"frame": int(push["frame"]), "hitstop": int(push.get("hitstop", 0) or 0),
              "target": push.get("part", "chest")}
    f = int(ev["frame"])
    hs = int(ev.get("hitstop", 0) or 0)
    fps = float(victim.get("fps", (attacker or {}).get("fps", 30)))
    M = float(body_mass or (victim.get("rig") or {}).get("mass", 80.0))
    dense = aj.evaluate(victim, [f])
    B = {n: v[0].copy() for n, v in dense["p"].items()}
    L = _leg_length(victim, {"p": B})
    B["head"] = _head_of(B, L)
    if push is None:
        imp = impulse(attacker, ev, M, gain)
    else:
        d = push_direction({"p": B}, push.get("direction"), push.get("yaw_deg", 0.0))
        dv = d * float(push.get("dv", 1.0)) * float(gain)
        imp = {"kind": push.get("name", "push"), "speed": 0.0, "effective_mass": 0.0,
               "impulse": M * dv, "impulse_Ns": float(M * np.linalg.norm(dv)), "dv": dv}
    J, dv = imp["impulse"], imp["dv"]
    part = _part_of(ev)
    hit = body_point({"p": B}, part, L)
    if ev.get("hit_point"):
        hit = np.asarray(ev["hit_point"], float)
    hips = B["hips"]
    uc = hips + 0.6 * (B["head"] - hips)
    lt = float(np.linalg.norm(B["head"] - hips)) * 1.15
    I_u = 0.55 * M * lt * lt / 12.0 + 0.55 * M * float(np.linalg.norm(uc - hips)) ** 2 * 0.25
    dL = np.cross(hit - uc, J)
    w0 = float(np.linalg.norm(dL)) / max(I_u, 1e-6)
    d = _unit(_flat(dv), (0, -1, 0))
    axis = _unit(dL, np.cross(UP, d))
    wn, zeta = 2 * math.pi * 1.4, 0.45
    lag_h, lag_a = 2.0 / fps, 1.0 / fps
    n = max(2, int(round(duration * fps)))
    fade0 = 0.75 * n                        # the last quarter eases to exactly zero

    def lean(t):
        return FLINCH_MAX * math.tanh(_osc(t, w0, wn, zeta) / FLINCH_MAX)

    out = {"lean": np.zeros(n + 1), "head": np.zeros(n + 1), "arm": np.zeros(n + 1)}
    head_rel = 0.0
    rmax = HEAD_RATE / fps
    for i in range(n + 1):
        t = i / fps
        fade = 1.0 if i <= fade0 else 1.0 - _smooth((i - fade0) / max(n - fade0, 1))
        raw = 1.3 * lean(t - lag_h) - lean(t)
        raw = HEAD_MAX * math.tanh(raw / HEAD_MAX)
        head_rel = head_rel + float(np.clip(raw - head_rel, -rmax, rmax))
        ar = 1.2 * lean(t - lag_a) - lean(t)
        out["lean"][i] = lean(t) * fade
        out["head"][i] = head_rel * fade
        out["arm"][i] = FLINCH_ARM * math.tanh(ar / FLINCH_ARM) * fade
    info = {"mode": "add", "kind": imp["kind"], "weapon_speed_ms": round(imp["speed"], 2),
            "effective_mass_kg": round(imp["effective_mass"], 2),
            "impulse_Ns": round(imp["impulse_Ns"], 1), "dv_ms": round(float(np.linalg.norm(dv)), 3),
            "lean_peak_deg": round(math.degrees(float(np.abs(out["lean"]).max())), 1),
            "hit_part": part, "hitstop": hs, "reaction_start": int(f + hs),
            "reaction_end": int(f + hs + n)}
    return dict(frame=f, hitstop=hs, t0=f + hs, fps=fps, axis=axis, info=info, dv=dv,
                pose=B, leg_length=L, **out)


STEP_MIN = 0.03     # 0.13: a push that would move the hips less than this (m) takes no step
STEP_MAX = 0.55     # the longest step back, as a share of the leg length
STEP_T = 0.24       # one foot's step, seconds
STEP_GAP = 0.7      # the second foot lifts this share of a step after the first
STEP_LIFT = 0.07    # foot lift at mid-step, x leg length (at most; short steps lift less)
STEP_LEAD = 0.17    # the hips may run this far (x leg length) ahead of the foot still planted


def step_back(fl, step="auto", scale=1.0):
    """0.13: an additive step back for a pushed body that keeps its own motion.

    fl: a flinch() result (its dv, pose and leg length are used). step: "auto" (the
    distance the push carries the hips, as in the step reaction: 0.8 dv / w) or a
    distance in metres. Both feet step the same distance along the push, the rear foot
    first, so the clip goes on from the same stance, only moved; outside its own step
    window each foot keeps the clip's own motion (a planted foot stays planted).
    Returns None when the step would be shorter than STEP_MIN, else a dict with, per
    frame from t0: hips (offset along d, metres), dip (vertical), and per foot
    ("L"/"R") an offset along d and a lift; plus d, distance, order and windows."""
    B, L, fps = fl["pose"], float(fl["leg_length"]), float(fl["fps"])
    dvh = _flat(np.asarray(fl["dv"], float))
    s = float(np.linalg.norm(dvh))
    d = _unit(dvh, -facing({"p": B}))
    w = math.sqrt(G / max(float(B["hips"][2]), 0.3))
    if step == "auto" or step is True:
        D = 0.8 * s / w * float(scale)
    else:
        D = float(step)
    D = min(D, STEP_MAX * L)
    if D < STEP_MIN:
        return None
    feet = [k for k in ("L", "R") if "foot_" + k in B]
    if len(feet) < 2:
        return None
    hips = np.asarray(B["hips"], float)
    feet.sort(key=lambda k: -float(np.dot(np.asarray(B["foot_" + k]) - hips, d)))
    Ts = max(4, int(round(STEP_T * fps)))
    a0 = max(1, int(round(0.05 * fps)))
    tau = 0.8 / w
    v0 = min(s * float(scale), 2.5 * D / tau) if step == "auto" or step is True else D / tau
    A, Bc = -D, v0 - D / tau

    def hx(i):
        t = i / fps
        return D + (A + Bc * t) * math.exp(-t / tau)

    # the second foot lifts STEP_GAP of a step after the first, sooner on a long push:
    # once the hips are STEP_LEAD_M ahead of it, a planted foot would be dragged
    a1 = a0 + int(round(STEP_GAP * Ts))
    for i in range(a0 + max(2, int(round(0.35 * Ts))), a1):
        if hx(i) >= STEP_LEAD * L:
            a1 = i
            break
    par = {"d": d, "distance": D, "order": feet, "Ts": Ts, "fps": fps, "L": L,
           "A": A, "B": Bc, "tau": tau, "lift_height": min(STEP_LIFT * L, 0.3 * D + 0.02)}
    return restep(par, (a0, a1))


def restep(plan, starts):
    """The per-frame arrays of a step_back plan for the given lift frames of its two
    feet (in plan["order"]), counted from t0; used again when a planted foot has to lift
    sooner. Returns the plan with n, windows, hips, dip, foot and lift filled in."""
    p = dict(plan)
    D, Ts, fps, L = p["distance"], p["Ts"], p["fps"], p["L"]
    starts = [int(a) for a in starts]
    n = max(a + Ts for a in starts) + int(round(0.12 * fps))
    hip = np.array([D + (p["A"] + p["B"] * i / fps) * math.exp(-i / fps / p["tau"])
                    for i in range(n + 1)])
    hip = np.clip(hip, 0.0, 1.08 * D)
    corr = D - hip[-1]          # land exactly on D at the end, so the clip goes on moved by D
    dip = np.zeros(n + 1)
    for i in range(n + 1):
        hip[i] += corr * _smooth(i / n)
        dip[i] = -0.25 * D * min(1.0, 0.12 * L / max(D, 1e-6)) * math.sin(math.pi * i / n) ** 2
    lift_h = p["lift_height"]
    foot, lift, win = {}, {}, {}
    for k, a in zip(p["order"], starts):
        o, h = np.zeros(n + 1), np.zeros(n + 1)
        for i in range(n + 1):
            u = min(max((i - a) / Ts, 0.0), 1.0)
            o[i] = D * _smooth(u)
            h[i] = lift_h * math.sin(math.pi * u) if 0 < u < 1 else 0.0
        foot[k], lift[k], win[k] = o, h, (a, a + Ts)
    p.update(n=n, hips=hip, dip=dip, foot=foot, lift=lift, windows=win)
    return p


ARM_TP = 0.09       # 0.13: an arm knocked by a blow peaks this long after it (s)


def arm_knock(fl, side, mode, deg, duration=None):
    """0.13: a knock on one arm on top of the clip: "in" (the shield or weapon driven
    along the push, into the body), "out" (the arm knocked outward, to its own side).
    Returns (axis, angles per frame from t0) for the upper arm, in radians: the
    rotation that moves the hand that way from the pose at the hit; it peaks after
    ARM_TP and settles back with the flinch."""
    B, fps = fl["pose"], float(fl["fps"])
    n = len(fl["lean"]) - 1
    sh, hd = "shoulder_" + side, "hand_" + side
    c, h = np.asarray(B["chest"], float), np.asarray(B["hips"], float)
    lat = _lateral_body({"p": B})
    S = np.asarray(B[sh], float) if sh in B else \
        c + lat * (1 if side == "L" else -1) * 0.17 + (c - h) * 0.35
    H = np.asarray(B[hd], float) if hd in B else S + np.array([0, 0, -0.5])
    v = _unit(H - S, (0, 0, -1))
    if mode == "out":
        u = lat * (1 if side == "L" else -1)
    else:
        u = _unit(_flat(np.asarray(fl["dv"], float)), -facing({"p": B}))
    axis = np.cross(v, u)
    if np.linalg.norm(axis) < 1e-3:
        axis = np.cross(v, UP) if mode == "out" else np.cross(UP, u)
    axis = _unit(axis)
    A = math.radians(float(deg))
    tp = ARM_TP
    fade0 = 0.75 * n
    ang = np.zeros(n + 1)
    for i in range(n + 1):
        x = (i / fps) / tp
        fade = 1.0 if i <= fade0 else 1.0 - _smooth((i - fade0) / max(n - fade0, 1))
        ang[i] = A * x * math.exp(1 - x) * fade
    return axis, ang


PRESETS = {
    # name: the push (dv m/s at strength 1, from the front), the step, the arm knock
    "shield_push_back": {"dv": 1.6, "part": "chest", "step": "auto",
                         "arm": ("L", "in", 18.0), "about": "the shield is driven into the "
                         "body, a step back"},
    "parry_arm_out": {"dv": 0.6, "part": "shoulder_L", "step": None,
                      "arm": ("L", "out", 35.0), "about": "a parry: the arm is thrown outward"},
    "attacker_recoil": {"dv": 1.0, "part": "chest", "step": "auto",
                        "arm": ("R", "in", 25.0), "about": "the attacker bounces off the "
                        "shield: the weapon arm is thrown back, a step back"},
}


def hit(attacker, victim=None, event=None, gain=1.0, mode="auto", pose="guard",
        library=None, body_mass=None, tol=0.01, spine_max_deg=None):
    """Attacker + victim in one go: places the victim if none is given
    (pose from library), builds the reaction, and adds the same hit-stop
    to the attacker so both clips share one timeline.
    Returns (attacker_doc, victim_doc, info)."""
    ev = find_event(attacker, event)
    if victim is None:
        victim = place_victim(attacker, pose, ev, library=library)
    vdoc, info = react(attacker, victim, ev, gain, mode, body_mass, tol=tol,
                       spine_max_deg=spine_max_deg)
    att = attacker
    hs = int(ev.get("hitstop", 0) or 0)
    if hs:
        att = aj.add_hitstop(attacker, int(ev["frame"]), hs)
        for e in att.get("events", []):
            if e.get("type") in ("impact", "hit") and e["frame"] == ev["frame"]:
                e["hitstop_applied"] = True
    a1 = aj.frame_range(att)[1]
    v1 = aj.frame_range(vdoc)[1]
    if a1 < v1:   # attacker holds its last pose while the victim finishes
        att = copy.deepcopy(att)
        att["frame_range"][1] = v1
    return att, vdoc, info


# ------------------------------------------------------------------ cli

def _cli(argv=None):
    import argparse
    import json
    import sys
    ap = argparse.ArgumentParser(description="Hit reaction from an attacker JSON (no Blender)")
    ap.add_argument("attacker")
    ap.add_argument("--victim", help="victim clip JSON (else placed from --library/--pose)")
    ap.add_argument("--library", help="pose library JSON")
    ap.add_argument("--pose", default="guard")
    ap.add_argument("--gain", type=float, default=1.0)
    ap.add_argument("--mode", default="auto", choices=("auto", "sway", "step", "fall"))
    ap.add_argument("--kind", choices=tuple(KINDS))
    ap.add_argument("-o", "--out", required=True, help="victim JSON to write")
    ap.add_argument("--attacker-out", help="attacker with hit-stop added")
    a = ap.parse_args(argv)
    att = aj.load(a.attacker)
    ev = find_event(att)
    if a.kind:
        ev["kind"] = a.kind
    vic = aj.load(a.victim) if a.victim else None
    att2, vdoc, info = hit(att, vic, ev, a.gain, a.mode, a.pose, a.library)
    aj.dump(vdoc, a.out)
    if a.attacker_out:
        aj.dump(att2, a.attacker_out)
    print(json.dumps(info, ensure_ascii=False), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
