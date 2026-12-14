"""Ballistic flight correction for the centre of mass. Pure numpy.

In the air nothing can push the body, so the CoM must follow a parabola
under gravity. We keep the take-off and landing CoM positions and the
air time, replace the CoM path in between with the parabola, and return
the per-frame offset that has to be added to the root (hips).

Take-off and landing velocities usually change too. To avoid a jump in
velocity (an impulse with no force behind it) the change is spread over
`blend` stance frames before take-off and after landing with cubic
Hermite curves: the push-off gets a bit deeper or shallower, the landing
absorbs the new speed.
"""
import math
import numpy as np

from .contacts import intervals


def flight_phases(any_contact):
    """(a, b): a = last contact frame before the air, b = first after.

    Air at the very start or end of the clip has no take-off or landing
    and is returned separately, not corrected.
    """
    air = ~np.asarray(any_contact, dtype=bool)
    inner, open_ = [], []
    n = len(air)
    for s, e in intervals(air):
        if s == 0 or e == n - 1:
            open_.append((s, e))
        else:
            inner.append((s - 1, e + 1))
    return inner, open_


def ballistic_path(p0, p1, T, n, g, up=2):
    """n samples (t = 0..T) of a parabola from p0 to p1 in time T."""
    t = np.linspace(0.0, T, n)
    s = t / T
    path = p0[None, :] + (p1 - p0)[None, :] * s[:, None]
    path[:, up] += 0.5 * g * t * (T - t)
    return path


def _h11(s):  # Hermite basis: 0 at both ends, slope 0 -> 1
    return s ** 3 - s ** 2


def _h10(s):  # Hermite basis: 0 at both ends, slope 1 -> 0
    return s ** 3 - 2 * s ** 2 + s


def correct(com, any_contact, fps, g=9.81, up=2, blend=4, max_g=3.0):
    """Offset to add to the root so the CoM flies ballistically.

    Returns (delta (F, 3), reports). Each report is a dict per flight
    with timings, apex heights, the air time this apex would need and
    the extra acceleration the push-off / landing blend asks for.
    """
    com = np.asarray(com, dtype=float)
    F = len(com)
    delta = np.zeros_like(com)
    inner, open_ = flight_phases(any_contact)
    reports = []
    dt = 1.0 / fps
    for a, b in inner:
        T = (b - a) * dt
        n = b - a + 1
        path = ballistic_path(com[a], com[b], T, n, g, up)
        delta[a:b + 1] += path - com[a:b + 1]

        # velocities: physical at the ends of the flight vs. animated
        horiz = (com[b] - com[a]) / T
        v_up = horiz.copy()
        v_dn = horiz.copy()
        v_up[up] = (com[b, up] - com[a, up]) / T + 0.5 * g * T
        v_dn[up] = (com[b, up] - com[a, up]) / T - 0.5 * g * T
        v_take = (com[a] - com[a - 1]) * fps if a > 0 else v_up
        v_land = (com[b + 1] - com[b]) * fps if b + 1 < F else v_dn
        dv0 = v_up - v_take
        dv1 = v_dn - v_land

        k0 = min(blend, a)
        if k0 > 0:
            Tw = k0 * dt
            s = np.arange(k0 + 1) / k0          # frames a-k0 .. a
            delta[a - k0:a + 1] += dv0[None, :] * (Tw * _h11(s))[:, None]
        k1 = min(blend, F - 1 - b)
        if k1 > 0:
            Tw = k1 * dt
            s = np.arange(k1 + 1) / k1          # frames b .. b+k1
            delta[b:b + k1 + 1] += dv1[None, :] * (Tw * _h10(s))[:, None]

        rel = com[a:b + 1, up] - (com[a, up] + (com[b, up] - com[a, up]) * np.linspace(0, 1, n))
        apex_anim = float(rel.max())
        apex_phys = g * T * T / 8.0
        need_T = math.sqrt(8 * max(apex_anim, 0.0) / g) if apex_anim > 0 else 0.0
        acc0 = 4 * np.linalg.norm(dv0) / (k0 * dt) / g if k0 else float("inf")
        acc1 = 4 * np.linalg.norm(dv1) / (k1 * dt) / g if k1 else float("inf")
        reports.append({
            "takeoff": a, "landing": b, "air_time": T,
            "apex_anim": apex_anim, "apex_phys": apex_phys,
            "air_time_for_anim_apex": need_T,
            "frames_for_anim_apex": need_T * fps,
            "takeoff_extra_g": float(acc0), "landing_extra_g": float(acc1),
            "too_hard": bool(acc0 > max_g or acc1 > max_g),
        })
    return delta, reports, open_


def estimate_gravity(com, a, b, fps, up=2):
    """Fit z(t) = c0 + c1 t + c2 t^2 on the flight frames, return -2*c2."""
    t = np.arange(a, b + 1) / fps
    z = np.asarray(com)[a:b + 1, up]
    c2 = np.polyfit(t, z, 2)[0]
    return -2.0 * c2
