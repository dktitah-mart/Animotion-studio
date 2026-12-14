"""Contact (fulcrum) detection for feet and hands. Pure numpy."""
import numpy as np


def _horizontal_speed(p, fps, up):
    """Per-frame horizontal speed, the slower of the step in and the step out: the last
    frame on the floor before a take-off (and the first after a landing) is still standing,
    a central difference would smear the air frame's speed onto it."""
    d = np.diff(p, axis=0) * fps
    d[:, up] = 0.0
    s = np.linalg.norm(d, axis=1)
    if len(s) == 0:
        return np.zeros(len(p))
    back = np.r_[s[0], s]
    fwd = np.r_[s, s[-1]]
    return np.minimum(back, fwd)


def _clean(mask, min_len=2, max_gap=1):
    m = mask.copy()
    n = len(m)
    # close short gaps
    i = 0
    while i < n:
        if not m[i]:
            j = i
            while j < n and not m[j]:
                j += 1
            if 0 < i and j < n and (j - i) <= max_gap:
                m[i:j] = True
            i = j
        else:
            i += 1
    # drop short contacts
    for s, e in intervals(m):
        if e - s + 1 < min_len:
            m[s:e + 1] = False
    return m


def intervals(mask):
    """Inclusive (start, end) frame indices of True runs."""
    out = []
    start = None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def detect(effectors, fps, up=2, height_tol=0.03, speed_tol=0.5,
           ground=None, min_len=3, max_gap=2, hysteresis=1.5):
    """Find when each effector touches the ground.

    effectors: {name: {point_name: array (F, 3)}}, e.g.
               {"foot_L": {"ankle": ..., "toe": ...}}
    A point is in contact on the frames where it is within height_tol of its
    own lowest height (or of `ground` if given) AND moves slower than
    speed_tol m/s horizontally. An effector is in contact when any point is.
    Frame by frame, not the whole low stretch: a walking foot skims the floor
    through the swing, and counting all of it as support dragged the foot
    along with the body (up to 1 m). Gaps of up to max_gap frames are closed,
    contacts shorter than min_len frames dropped.
    Returns {name: bool array (F,)}.
    """
    out = {}
    for name, pts in effectors.items():
        m = None
        near = None
        for p in pts.values():
            p = np.asarray(p, dtype=float)
            z = p[:, up]
            sp = _horizontal_speed(p, fps, up)
            # standing height from the slow frames only: a foot dipping in the air (a jump
            # pushed onto the physics arc) must not move it, a sunk stance should
            slow_z = z[sp < speed_tol]
            zs = slow_z if len(slow_z) >= 3 else z
            if ground is None:
                base = np.percentile(zs, 2)
            else:
                base = ground + max(0.0, np.percentile(zs, 2) - ground)
            low = z - base < height_tol
            c = low & (sp < speed_tol)
            n = low & (sp < speed_tol * hysteresis)
            m = c if m is None else (m | c)
            near = n if near is None else (near | n)
        m = _clean(m, min_len=min_len, max_gap=max_gap)
        out[name] = _grow(m, near)
    return out


def _grow(mask, near):
    """Hysteresis: a contact starts and ends on the frames where the foot is still low and
    only a little faster than the threshold (a landing foot slows over a frame or two)."""
    m = mask.copy()
    for s, e in intervals(mask):
        i = s - 1
        while i >= 0 and near[i] and not m[i]:
            m[i] = True
            i -= 1
        i = e + 1
        while i < len(m) and near[i] and not m[i]:
            m[i] = True
            i += 1
    return m


def fade_in(fade):
    """Frames of ramp before a contact. The landing keeps a short ramp (a long one drags the
    swinging foot onto its spot early); the lift-off uses the full fade."""
    return min(2, fade)


def _ramp(k, fade):
    t = 1.0 - k / (fade + 1)
    return t * t * (3 - 2 * t)


def lock_weights(mask, fade=2, fi=None):
    """Per-frame lock weight: 1 inside a contact, smooth ramp outside
    (fi frames before it, default fade_in(fade); fade frames after it)."""
    n = len(mask)
    w = mask.astype(float)
    if fade <= 0:
        return w
    fi = fade_in(fade) if fi is None else int(fi)
    for s, e in intervals(mask):
        for k in range(1, fi + 1):
            if s - k >= 0:
                w[s - k] = max(w[s - k], _ramp(k, fi))
        for k in range(1, fade + 1):
            if e + k < n:
                w[e + k] = max(w[e + k], _ramp(k, fade))
    return w


def owner_interval(mask, frame, fade=2):
    """The contact interval that drives the lock at `frame`, or None."""
    best = None
    for s, e in intervals(mask):
        if s - fade <= frame <= e + fade:
            d = 0 if s <= frame <= e else min(abs(frame - s), abs(frame - e))
            if best is None or d < best[0]:
                best = (d, (s, e))
    return None if best is None else best[1]
