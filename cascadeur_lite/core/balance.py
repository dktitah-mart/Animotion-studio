"""Static balance check over the support polygon. Pure numpy."""
import numpy as np


def convex_hull(pts):
    """Monotone chain on 2D points, counter-clockwise, no repeats."""
    pts = sorted(set(map(tuple, np.round(pts, 6))))
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def distance_outside(point, hull):
    """0 if inside the polygon (or on it), else distance to it."""
    if len(hull) == 0:
        return float("inf")
    if len(hull) == 1:
        return float(np.linalg.norm(point - hull[0]))
    inside = len(hull) >= 3
    best = float("inf")
    n = len(hull)
    for i in range(n if len(hull) >= 3 else 1):
        a, b = hull[i], hull[(i + 1) % n]
        e = b - a
        if inside and e[0] * (point[1] - a[1]) - e[1] * (point[0] - a[0]) < 0:
            inside = False
        t = np.clip(np.dot(point - a, e) / max(np.dot(e, e), 1e-12), 0, 1)
        best = min(best, float(np.linalg.norm(point - (a + t * e))))
    return 0.0 if inside else best


def check(com, contacts, contact_points, fps, up=2, margin=0.02, still_speed=0.3):
    """Frames where the body stands still but the CoM is off the support.

    contacts: {effector: bool (F,)}
    contact_points: {effector: [array (F, 3), ...]} points of each effector
    Only "still" frames are judged (horizontal CoM speed < still_speed):
    while walking or lunging the CoM leaves the support on purpose.
    Returns list of (frame, distance_m).
    """
    com = np.asarray(com, dtype=float)
    axes = [i for i in range(3) if i != up]
    v = np.gradient(com, axis=0) * fps
    v[:, up] = 0
    speed = np.linalg.norm(v, axis=1)
    bad = []
    for f in range(len(com)):
        if speed[f] >= still_speed:
            continue
        pts = [p[f][axes] for name, plist in contact_points.items()
               if contacts[name][f] for p in plist]
        pts = [q for q in pts if np.all(np.isfinite(q))]
        if not pts:
            continue
        hull = convex_hull(np.array(pts))
        d = distance_outside(com[f][axes], hull)
        if d > margin:
            bad.append((f, d))
    return bad
