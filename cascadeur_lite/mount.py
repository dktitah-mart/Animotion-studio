"""0.45: a shield strapped to the forearm (porpax + antilabe), for the Punic/Libyan aspis and the
Greek hoplon (0.52). The Roman scutum stays in the fist (props.gd seat on LeftHand).

The board rides on the forearm bone: the forearm passes through the porpax near the board's
centre and the fist holds the antilabe near the rim. In the game's terms that is one props.gd
entry on the forearm socket (file, socket, slot, len, grip, axes, at): `forearm_entry()` works
it out from a pose. Because the board is fixed to the forearm, the fist can only stay on the
antilabe if the wrist stays straight: `strap_wrist()` is the solver step that keeps it so on any
pose or frame, and `check_strap()` measures the fist-to-antilabe gap, the wrist and the board in
the body. All numpy on gamepack.Body, glTF space of body.glb.
"""
import math

import numpy as np

from . import gamepack as gp
from . import poses

FOREARM = {"L": ("LeftForeArm_d", "LeftHand_d", "LeftHand"), "R": ("RightForeArm", "RightHand_d", "RightHand")}
SKIP = {"L": ("LeftArm", "LeftForeArm_d"), "R": ("RightArm", "RightForeArm")}


def _g(body, P):
    return poses.globals_of(body, poses.locals_of(body, P))


def strap_wrist(body, P, side="L", limits=None):
    """The wrist (hand_d) to its neutral: the hand in line with the forearm, as the board forces it."""
    limits = limits or gp.Limits(body)
    fa, wr, _hd = FOREARM[side]
    loc = poses.locals_of(body, P)
    loc[body.names[wr]][1] = gp._n(limits.J[wr]["rest"])
    P = dict(P)
    P["bones"] = poses.from_locals(body, loc)
    return P


def grip_point(body, g, side="L"):
    """The fist's grip point: props.gd's HAND offset in the hand socket (where the game seats a
    hand-held item's grip)."""
    _fa, _wr, hd = FOREARM[side]
    G = g[body.names[hd]]
    return (G @ np.append(np.asarray(gp.HAND, float), 1.0))[:3]


def forearm_entry(body, P, side="L", diameter=0.90, antilabe_in=0.07, standoff=0.05, thick=0.03,
                  file="aspis_LOD0.glb", slot="shield", face="out", limits=None):
    """props.gd entry of a round board strapped to the forearm, worked out on pose P (its wrist set
    straight first). Model convention as SHIELD_HAND: model Y = up on the face, Z = the face's
    front, X = across. On the forearm: model X runs along the forearm toward the hand, model Z
    (the face) looks away from the chest (`face="out"`, default), or a given direction in body
    space (a 3-vector). The antilabe (the fist) sits `antilabe_in` inside the rim, so the
    porpax lands near the centre. Returns (entry, report)."""
    P = strap_wrist(body, P, side, limits)
    fa, wr, hd = FOREARM[side]
    g = _g(body, P)
    Gf = g[body.names[fa]]
    Rf = gp._ortho(Gf[:3, :3])
    E, W = Gf[:3, 3], g[body.names[wr]][:3, 3]
    a = gp._n(W - E)
    grip = grip_point(body, g, side)
    on_axis = E + a * float((grip - E) @ a)
    if isinstance(face, str):
        chest = g[body.names["Spine2"]][:3, 3]
        d = 0.5 * (E + W) - chest
    else:
        d = np.asarray(face, float)
    d = gp._n(d - a * float(d @ a))
    R_ = 0.5 * diameter
    centre = on_axis - a * (R_ - antilabe_in) + d * (standoff + 0.5 * thick)
    to_local = lambda v: Rf.T @ v
    aL, dL = gp._n(to_local(a)), gp._n(to_local(d))
    yL = gp._n(np.cross(dL, aL))
    at = Rf.T @ (centre - E)
    r3 = lambda v: tuple(round(float(x), 4) for x in v)
    entry = {"file": file, "socket": fa, "slot": slot, "len": round(diameter, 3), "grip": 0.5,
             "axes": (r3(aL), r3(yL), r3(dL)), "at": r3(at), "shield": True, "mount": "forearm"}
    porpax = float((centre - E) @ a) / max(float(np.linalg.norm(W - E)), 1e-6)
    rep = {"porpax_along_forearm": round(porpax, 2), "antilabe_from_centre_m": round(R_ - antilabe_in, 3)}
    return entry, rep


def entry_gd(name, entry):
    """The entry as a props.gd ITEMS line."""
    v = lambda t: "Vector3(%s)" % ", ".join("%g" % x for x in t)
    ax = "[%s]" % ", ".join(v(t) for t in entry["axes"])
    return ('"%s": {"file": "%s", "socket": "%s", "slot": "%s", "len": %g, "grip": %g, "axes": %s, "at": %s, '
            '"shield": true},' % (name, entry["file"], entry["socket"], entry["slot"], entry["len"],
                                  entry["grip"], ax, v(entry["at"])))


def disc_points(diameter=0.9, thick=0.03, n=24, rings=5):
    """A round board in the model convention (Y up on the face, Z front), centred on its box."""
    pts = []
    R_ = 0.5 * diameter
    for k in range(rings + 1):
        r = R_ * k / rings
        m = max(1, int(n * k / rings))
        for i in range(m):
            t = 2 * math.pi * i / m
            for z in (-0.5 * thick, 0.5 * thick):
                pts.append((r * math.cos(t), r * math.sin(t), z))
    return np.array(pts)


def board_points(body, g, entry, pts=None):
    pts = disc_points(entry["len"]) if pts is None else pts
    xf = gp.prop_xf(entry, pts.min(0), pts.max(0))
    G = g[body.names[entry["socket"]]] @ xf
    return pts @ G[:3, :3].T + G[:3, 3]


def check_strap(body, P, entry, side="L", limits=None, caps=None, pts=None):
    """On pose P: fist-to-antilabe gap (mm), wrist over its limits, deepest board point in the body
    (own forearm/upper arm skipped: the board lies on them)."""
    limits = limits or gp.Limits(body)
    caps = caps or gp.capsules(body)
    fa, wr, hd = FOREARM[side]
    loc = poses.locals_of(body, P)
    g = poses.globals_of(body, loc)
    B = board_points(body, g, entry, pts)
    depth, where = gp.prop_depth(body, caps, g, B, skip=SKIP[side])
    # the antilabe: on the board's inner face, `len/2 - antilabe` from the centre toward the hand
    Gf = g[body.names[fa]]
    a = gp._n(g[body.names[wr]][:3, 3] - Gf[:3, 3])
    centre = (Gf @ np.append(np.asarray(entry["at"], float), 1.0))[:3]
    grip = grip_point(body, g, side)
    along = float((grip - centre) @ a)
    return {"board_in_body_mm": round(1000 * depth, 1), "board_in": where,
            "wrist_over_deg": round(limits.excess(wr, loc[body.names[wr]][1]), 1),
            "fist_from_centre_m": round(along, 3)}
