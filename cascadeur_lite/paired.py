"""Two clips played against each other (Cascadeur Lite 0.49): the shield faces of two men who meet.

The attacker stands at the origin facing +Z (glTF body space, +X his left). The defender's clip is
turned `yaw_deg` about +Y and moved by `offset` = (x, z); it starts `delay` frames after the
attacker's (negative: before). The check works on a 2D grid across the line (x, height): in every
cell where both scuta have points, the defender's front face (its points nearest the attacker) has
to stay in front of the attacker's front face. A negative gap is one board through the other.
The same for each man's body against the other's board.

    fit_pair(...)   the offset that makes the boards touch at the contact frame, and the check
"""
import math

import numpy as np

from . import gamepack as gp

CELL = 0.05
PASS_TOL = 0.015          # a board may sink this far into the other (the rim, the boss): more is a pass-through


def _yaw(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


class Side:
    """One clip on the body with its scutum: per-frame board points and skin (body space)."""

    def __init__(self, clip_glb, body, scutum_glb, skin_every=6, loop=False):
        self.body = body
        self.loop = loop
        self.clip = gp.Clip(clip_glb, body)
        self.n = self.clip.n_frames
        pts = gp.model_points(scutum_glb)
        self.xf = gp.prop_xf("scutum", pts.min(0), pts.max(0))
        self.pts = pts[::max(1, len(pts) // 1500)]
        self.sock = body.names[gp.ITEMS["scutum"]["socket"]]
        self.every = skin_every
        self._cache = {}

    def at(self, k):
        k = int(k) % (self.n - 1) if self.loop else int(min(max(k, 0), self.n - 1))
        if k not in self._cache:
            g = self.body.globals(self.clip, k / gp.FPS)
            G = g[self.sock] @ self.xf
            board = self.pts @ G[:3, :3].T + G[:3, 3]
            V = self.body.skin(g)[::self.every]
            self._cache[k] = (board, V, g[self.body.names["Hips"]][:3, 3].copy())
        return self._cache[k]


def _cells(P):
    return np.floor(P[:, [0, 1]] / CELL).astype(int)


def front_gap(near, far):
    """near faces +Z, far faces -Z (both in the attacker's space). Per shared (x, height) cell:
    far's smallest z minus near's largest z. Returns (min gap, cells shared) or (None, 0)."""
    cn, cf = _cells(near), _cells(far)
    kn = cn[:, 0] * 100003 + cn[:, 1]
    kf = cf[:, 0] * 100003 + cf[:, 1]
    zmax = {}
    for key, z in zip(kn.tolist(), near[:, 2].tolist()):
        if z > zmax.get(key, -1e9):
            zmax[key] = z
    zmin = {}
    for key, z in zip(kf.tolist(), far[:, 2].tolist()):
        if z < zmin.get(key, 1e9):
            zmin[key] = z
    shared = set(zmax) & set(zmin)
    if not shared:
        return None, 0
    return min(zmin[c] - zmax[c] for c in shared), len(shared)


def pair_frames(att, dfn, offset, yaw_deg=180.0, delay=0, frames=None):
    """Per attacker frame: board-to-board gap, attacker skin to defender board, defender skin to
    attacker board, shared board cells, and the hips' distance."""
    Ry = _yaw(yaw_deg)
    off = np.array([offset[0], 0.0, offset[1]])
    out = []
    for k in (frames if frames is not None else range(att.n)):
        ba, va, ha = att.at(k)
        bd, vd, hd = dfn.at(k - delay)
        bd = bd @ Ry.T + off
        vd = vd @ Ry.T + off
        hd = Ry @ hd + off
        g_bb, n_bb = front_gap(ba, bd)
        g_ab, _ = front_gap(va, bd)
        g_ba, _ = front_gap(ba, vd)
        out.append({"frame": int(k), "board_gap_m": g_bb, "board_cells": n_bb, "att_body_to_def_board_m": g_ab,
                    "att_board_to_def_body_m": g_ba, "hips_dist_m": float(np.hypot(*(hd - ha)[[0, 2]]))})
    return out


def board_centre_x(side, k):
    b, _, h = side.at(k)
    return float(np.median(b[:, 0]) - h[0])


def fit_pair(att_glb, def_glb, body_glb, scutum_glb, att_contact, def_contact, yaw_deg=180.0, touch=0.0,
             frontage=None, loop=False):
    """Place the defender so the boards are lined up across the line and touch at the contact frame
    (gap `touch`), then check every frame. Returns (sync, report)."""
    body = gp.Body(body_glb)
    att, dfn = Side(att_glb, body, scutum_glb, loop=loop), Side(def_glb, body, scutum_glb, loop=loop)
    delay = att_contact - def_contact
    # across the line: the defender's board (his left, our right once he faces us) in front of ours
    xa, xd = board_centre_x(att, att_contact), board_centre_x(dfn, def_contact)
    ha, hd = att.at(att_contact)[2], dfn.at(def_contact)[2]
    ox = ha[0] + xa + xd + hd[0]
    g0 = pair_frames(att, dfn, (ox, 0.0), yaw_deg, delay, frames=[att_contact])[0]["board_gap_m"]
    if g0 is None:
        raise ValueError("the boards do not face each other at the contact frame")
    oz = touch - g0
    rows = pair_frames(att, dfn, (ox, oz), yaw_deg, delay)
    fails = []
    gaps = [(r["frame"], r["board_gap_m"]) for r in rows if r["board_gap_m"] is not None]
    worst = min(gaps, key=lambda t: t[1])
    if worst[1] < -PASS_TOL:
        fails.append(f"boards pass through each other by {1000 * -worst[1]:.0f} mm at frame {worst[0]}")
    for key, label in (("att_body_to_def_board_m", "attacker's body into the defender's board"),
                       ("att_board_to_def_body_m", "attacker's board into the defender's body")):
        vals = [(r["frame"], r[key]) for r in rows if r[key] is not None]
        if vals:
            w = min(vals, key=lambda t: t[1])
            if w[1] < -PASS_TOL:
                fails.append(f"{label} by {1000 * -w[1]:.0f} mm at frame {w[0]}")
    first_touch = next((f for f, g in gaps if g <= 0.01), None)
    rep = {"offset_m": [round(ox, 4), round(oz, 4)], "yaw_deg": yaw_deg, "def_start_frame": delay,
           "board_gap_at_contact_m": round(touch, 4), "board_gap_min_m": round(worst[1], 4),
           "board_gap_min_frame": worst[0], "first_touch_frame": first_touch,
           "board_cells_at_contact": next(r["board_cells"] for r in rows if r["frame"] == att_contact),
           "per_frame": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows],
           "fails": fails, "ok": not fails}
    if frontage is not None:
        rep["frontage_m"] = frontage
        rep["files_apart"] = round(abs(ox) / frontage, 2)
    sync = {"fps": gp.FPS, "attacker_frames": att.n, "defender_frames": dfn.n,
            "defender_start_frame": delay,
            "victim_offset_m": [round(ox, 4), round(oz, 4)], "victim_yaw_deg": yaw_deg,
            "sync_distance_m": round(float(math.hypot(ox, oz)), 4),
            "contact_frame": {"attacker": att_contact, "defender": def_contact},
            "space": "glTF body space of the attacker at his clip's first frame: +X his left, +Z forward"}
    return sync, rep
