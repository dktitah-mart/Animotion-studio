"""Segment mass model and centre of mass.

Pure numpy, no bpy. Positions are world-space arrays in metres.

Mass fractions follow de Leva (1996), adjusted Zatsiorsky-Seluyanov
table for adult males. Bones do not match anatomical segments exactly,
so the CoM ratios along a bone are approximations: good enough for a
CoM trajectory, not for biomechanics research.
"""
import numpy as np

# role -> (fraction of body mass, CoM position along bone from head 0..1)
SEGMENTS = {
    "head": (0.0694, 0.5),
    "chest": (0.1596, 0.5),
    "spine": (0.1633, 0.5),
    "hips": (0.1117, 0.5),
    "upper_arm_L": (0.0271, 0.577),
    "upper_arm_R": (0.0271, 0.577),
    "forearm_L": (0.0162, 0.457),
    "forearm_R": (0.0162, 0.457),
    "hand_L": (0.0061, 0.5),
    "hand_R": (0.0061, 0.5),
    "thigh_L": (0.1416, 0.41),
    "thigh_R": (0.1416, 0.41),
    "shin_L": (0.0433, 0.446),
    "shin_R": (0.0433, 0.446),
    "foot_L": (0.0137, 0.44),
    "foot_R": (0.0137, 0.44),
}

# where a missing segment's mass goes
FALLBACK = {
    "head": ["neck", "chest", "spine"],
    "chest": ["spine", "hips"],
    "spine": ["chest", "hips"],
    "hips": ["spine", "chest"],
}


def resolve_segments(available):
    """Return {role: (fraction, ratio)} for the roles the rig has.

    Mass of a missing trunk/head role is moved to the first fallback
    role that exists, so the total stays 100 %.
    """
    out = {}
    for role, (frac, ratio) in SEGMENTS.items():
        if role in available:
            f0, r0 = out.get(role, (0.0, ratio))
            out[role] = (f0 + frac, ratio)
            continue
        for fb in FALLBACK.get(role, []):
            if fb in available:
                f0, r0 = out.get(fb, (0.0, SEGMENTS.get(fb, (0, 0.5))[1]))
                out[fb] = (f0 + frac, r0)
                break
    return out


def centre_of_mass(segments, body_mass=80.0, extras=()):
    """CoM per frame.

    segments: {role: array (F, 2, 3)} with bone head and tail per frame.
    extras: iterable of (role, kg, ratio) for a weapon or shield held
            in a bone (ratio along that bone, 1.0 = tail).
    Returns (com (F, 3), total_mass).
    """
    table = resolve_segments(set(segments))
    if not table:
        raise ValueError("no mapped bones to compute a centre of mass")
    total = 0.0
    acc = None
    items = [(role, frac * body_mass, ratio) for role, (frac, ratio) in table.items()]
    items += [(r, kg, ratio) for r, kg, ratio in extras if kg > 0 and r in segments]
    for role, kg, ratio in items:
        ht = np.asarray(segments[role], dtype=float)
        p = ht[:, 0] + ratio * (ht[:, 1] - ht[:, 0])
        acc = p * kg if acc is None else acc + p * kg
        total += kg
    return acc / total, total
