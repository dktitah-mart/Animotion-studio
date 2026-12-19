"""Hastatus paired exchanges with contact (Cascadeur Lite 0.50): two men across the line.

  thrust_board   the attacker's thrust is stopped by the defender's board (thrust / hit_shield_light)
  bash_stab      the umbo punched into his sword side, then the thrust round his board's edge goes in
                 (bash, stab_close / hit_shield_light, hit_torso_heavy)
  parry_counter  the thrust is knocked aside by the rim of his board and he thrusts back
                 (thrust_parried, hit_torso_light / parry_counter)

One new clip, parry_counter: the board's rim swept across at the blade (frame PARRY), then thrust_c.

Each exchange is a timeline of beats: clips played one after the other per man (each starts and ends
on reen_guard_k, the guard held between them). The defender stands facing the attacker (yaw 180)
at victim_offset_m, placed so the blow that decides the exchange lands: the point on his board, or
the point 5 cm into the body it is aimed at. Then every frame is checked: the point never deeper
than 1.5 cm into a board, boards not through each other, no body through a board. On the 5 frames
of a parry the point may bite up to 4 cm into the board it strikes (PARRY_BITE): that is the blow.
Writes clips_glb/<exchange>_sync.json (the 0.49 sync_meta, with the beats) and
previews/<exchange>_pair_check.json.

    python build_hastatus_exchanges.py [--only parry_counter_clip|exchanges]
"""
import os
import sys
import json
import math

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_hastatus_relaxed as R  # noqa: E402
import build_hastatus_charge as C  # noqa: E402
import build_hastatus_hits as H  # noqa: E402
import build_hastatus_strikes as S  # noqa: E402
from build_hastatus_relaxed import B, G, X, Y, Z, gp, copy_loc, blend, plant_feet, feet_of  # noqa: E402
from cascadeur_lite import paired  # noqa: E402

CLIPS, PREV, FPS = C.CLIPS, C.PREV, C.FPS
GUARD = C.GUARD
PARRY = 6
PARRY_N = 13
PASS_TOL = paired.PASS_TOL
PARRY_BITE = 0.04            # the parried point may bite this far into the board for the 5 frames of the blow
STAB_DEPTH = 0.05


# --------------------------------------------------------------------------- the parry-counter clip
def parry_counter():
    gG = feet_of(GUARD)
    sp = dict(yaw=[(0, 0), (PARRY - 2, -6), (PARRY, -12), (9, -6), (PARRY_N, 0)],
              pitch=[(0, 0), (PARRY, 4), (PARRY_N, 0)],
              hip=[(0, (0, 0, 0)), (PARRY, (0, -0.03, 0.04)), (PARRY_N, (0, 0, 0))])
    fr = []
    for k in range(PARRY_N + 1):
        L = copy_loc(GUARD)
        L[C.HI][0] = C.hips_pos(GUARD) + C.track(sp["hip"], k)
        C.turn_trunk(L, float(C.track(sp["yaw"], k)), float(C.track(sp["pitch"], k)))
        b = H.kick(k, 1, PARRY_N, rise=PARRY - 1)          # the board's rim swept across to his right
        if b > 1e-4:
            R.rotw(L, "LeftArm", Y, -18.0 * b)
            R.rotw(L, "LeftShoulder", Y, -8.0 * b)
        plant_feet(L, {"L": gG["L"], "R": gG["R"]})
        fr.append(L)
    fr[0], fr[-1] = copy_loc(GUARD), copy_loc(GUARD)
    th, _ = R._clip_locals(os.path.join(CLIPS, "thrust_c.glb"))
    fr = fr + th[1:]
    contact = PARRY_N + S.CONTACT
    return C.finish("parry_counter", fr, "once", {"start": "reen_guard_k", "end": "reen_guard_k"},
                    "Rim parry, then a thrust back round the edge",
                    {"parry": PARRY, "contact": contact, "guard": len(fr) - 1},
                    {"pair": "parry_counter_sync.json", "counter": "thrust_c from frame %d" % PARRY_N})


# --------------------------------------------------------------------------- timelines
class Man:
    """A man's beats: [(clip, start_frame)], the guard held between and after."""

    def __init__(self, beats, scutum, every=4):
        self.beats = []
        for clip, start in beats:
            c = gp.Clip(os.path.join(CLIPS, f"{clip}.glb"), B)
            self.beats.append((clip, start, c, paired.Side(os.path.join(CLIPS, f"{clip}.glb"), B, scutum, skin_every=every)))
        self.end = max(s + c.n_frames - 1 for _, s, c, _ in self.beats)
        self._g = {}

    def where(self, t):
        cur = self.beats[0]
        for b in self.beats:
            if t >= b[1]:
                cur = b
        clip, s, c, side = cur
        return c, side, int(min(max(t - s, 0), c.n_frames - 1))

    def globals(self, t):
        c, _side, k = self.where(t)
        key = (id(c), k)
        if key not in self._g:
            self._g[key] = B.globals(c, k / FPS)
        return self._g[key]

    def board_skin(self, t):
        _c, side, k = self.where(t)
        board, V, _h = side.at(k)
        return board, V

    def tip(self, t):
        return S.tip_and_dir(self.globals(t))[0]

    def blade(self, t, n=8):
        """Points along the blade, the point first, back to the hilt (0.45 m)."""
        T, d = S.tip_and_dir(self.globals(t))
        return np.array([T - d * (0.45 * i / (n - 1)) for i in range(n)])


def turned(P, off):
    """The defender's points into the attacker's space: turned 180 about Y, then moved."""
    Q = np.array(P, float).reshape(-1, 3).copy()
    Q[:, 0], Q[:, 2] = -Q[:, 0] + off[0], -Q[:, 2] + off[1]
    return Q


def window(P, x, y, r=0.06):
    m = (np.abs(P[:, 0] - x) < r) & (np.abs(P[:, 1] - y) < r)
    return P[m]


def depth_at(point, surface_pts, facing=+1):
    """How far `point` is behind the face of `surface_pts` that looks at it (facing +1: the face
    looks to -Z, toward the attacker). None if the surface has no points around it."""
    w = window(surface_pts, point[0], point[1])
    if not len(w):
        return None
    face = w[:, 2].min() if facing > 0 else w[:, 2].max()
    return float(point[2] - face) if facing > 0 else float(face - point[2])


def place_on_board(att, dfn, ta, td):
    """The defender's board centred on the attacker's point at ta, its face on it."""
    T = att.tip(ta)
    Bd, _ = dfn.board_skin(td)
    ox = T[0] + float(np.median(Bd[:, 0]))
    w = window(turned(Bd, (ox, 0.0)), T[0], T[1], 0.08)
    if not len(w):
        raise ValueError("the point is not in front of his board")
    oz = T[2] - float(w[:, 2].min())
    return ox, oz


def place_in_body(att, dfn, ta, td, attacker_strikes=True, depth=STAB_DEPTH, chest_bone="Spine2", side=0.0):
    """The striker's point `depth` into the other man's body, on his chest line."""
    if attacker_strikes:
        T = att.tip(ta)
        chest = dfn.globals(td)[B.names[chest_bone]][:3, 3]
        _b, V = dfn.board_skin(td)
        ox = T[0] + chest[0]
        w = window(turned(V, (ox, 0.0)), T[0], T[1], 0.08)
        oz = T[2] - depth - float(w[:, 2].min())
        return ox, oz
    T = dfn.tip(td)                            # the defender strikes: his point in his space
    chest = att.globals(ta)[B.names[chest_bone]][:3, 3]
    _b, V = att.board_skin(ta)
    ox = chest[0] + side + T[0]                # -T.x + ox = chest.x (+ side: to his left of it)
    w = window(V, chest[0], T[1], 0.08)
    face = float(w[:, 2].max())                # his chest's front (looks to +Z, toward the defender)
    oz = face - depth + T[2]                   # -T.z + oz = face - depth
    return ox, oz


def through(blade, board, facing=+1):
    """How deep the deepest point of the blade sits inside the board's slab (its local front and back
    faces, 6 cm round each point); 0 if none is inside. facing +1: the board's front looks to -Z."""
    worst = 0.0
    for p in blade:
        w = window(board, p[0], p[1])
        if len(w) < 3:
            continue
        lo, hi = float(w[:, 2].min()), float(w[:, 2].max())
        if lo - 0.002 < p[2] < hi + 0.002:
            worst = max(worst, (p[2] - lo) if facing > 0 else (hi - p[2]))
    return worst


def check(att, dfn, off, events):
    end = max(att.end, dfn.end)
    rows, fails = [], []
    worst = {"tip_a_in_def_board": (None, 1e9), "tip_d_in_att_board": (None, 1e9), "boards": (None, 1e9),
             "att_body_def_board": (None, 1e9), "att_board_def_body": (None, 1e9)}
    parry, parry_bite = events.get("rim_on_blade"), (None, 1e9)
    for t in range(end + 1):
        ba, va = att.board_skin(t)
        bd, vd = dfn.board_skin(t)
        bd, vd = turned(bd, off), turned(vd, off)
        ta, td = att.tip(t), turned(dfn.tip(t), off)[0]
        r = {"frame": t}
        r["boards"] = paired.front_gap(ba, bd)[0]
        r["att_body_def_board"] = paired.front_gap(va, bd)[0]
        r["att_board_def_body"] = paired.front_gap(ba, vd)[0]
        da = depth_at(ta, bd, +1)
        r["point_a_to_def_board"] = None if da is None else -da       # info: + in front of his board's face
        r["tip_a_in_def_board"] = -through(att.blade(t), bd, +1)
        r["tip_d_in_att_board"] = -through(turned(dfn.blade(t), off), ba, -1)
        hit = r["tip_a_in_def_board"]
        if parry is not None and abs(t - parry) <= 2 and hit is not None:
            # the parry itself: the point strikes his board and is knocked off it. A blade that bites
            # into the wood up to PARRY_BITE for these frames is the blow, not a blade through the board
            if hit < parry_bite[1]:
                parry_bite = (t, hit)
            r = dict(r, tip_a_in_def_board=None)
        for k in worst:
            if r[k] is not None and r[k] < worst[k][1]:
                worst[k] = (t, r[k])
        rows.append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    labels = {"tip_a_in_def_board": "the attacker's point through the defender's board",
              "tip_d_in_att_board": "the defender's point through the attacker's board",
              "boards": "the boards through each other", "att_body_def_board": "attacker's body into the defender's board",
              "att_board_def_body": "attacker's board into the defender's body"}
    for k, (t, v) in worst.items():
        if t is not None and v < -PASS_TOL:
            fails.append(f"{labels[k]} by {1000 * -v:.0f} mm at frame {t}")
    if parry_bite[0] is not None:
        worst["parry_bite"] = parry_bite
        if parry_bite[1] < -PARRY_BITE:
            fails.append(f"the parried point goes {1000 * -parry_bite[1]:.0f} mm into his board at frame "
                         f"{parry_bite[0]} (the blow may bite {1000 * PARRY_BITE:.0f} mm)")
    return rows, {k: (t, round(v, 4) if t is not None else None) for k, (t, v) in worst.items()}, fails


def body_depth(point, V, facing):
    d = depth_at(point, V, facing)
    return d


EX = {
    "thrust_board": dict(
        att=[("thrust", 0)], dfn=[("hit_shield_light", 16 - H.HIT)],
        place=("board", 16, H.HIT), contacts={"attacker_point_on_board": 16},
        label="Thrust stopped by the board"),
    "bash_stab": dict(
        att=[("bash", 0), ("stab_close", 37)], dfn=[("hit_shield_light", 18 - H.HIT), ("hit_torso_heavy", 37 + 16 - H.HIT)],
        place=("stab_att", 37 + 16, H.HIT), contacts={"bash_board_on_board": 18, "stab": 37 + 16},
        label="Umbo punch, then the thrust round the board"),
    "parry_counter": dict(
        att=[("thrust_parried", 0), ("hit_torso_light", S.PARRIED - PARRY + PARRY_N + S.CONTACT - H.HIT)],
        dfn=[("parry_counter", S.PARRIED - PARRY)],
        place=("stab_def", S.PARRIED - PARRY + PARRY_N + S.CONTACT, PARRY_N + S.CONTACT),
        contacts={"rim_on_blade": S.PARRIED, "counter": S.PARRIED - PARRY + PARRY_N + S.CONTACT},
        label="Thrust knocked aside by the rim, the counter-thrust goes in"),
}


def exchange(name):
    ex = EX[name]
    att, dfn = Man(ex["att"], C.SCUTUM_GLB), Man(ex["dfn"], C.SCUTUM_GLB)
    kind, t_abs, t_def_local = ex["place"]
    if kind == "board":
        off = place_on_board(att, dfn, t_abs, t_abs)
    elif kind == "stab_att":
        off = place_in_body(att, dfn, t_abs, t_abs, True)
    else:
        off = place_in_body(att, dfn, t_abs, t_abs, False, side=-0.15)
    rows, worst, fails = check(att, dfn, off, ex["contacts"])
    at = {}
    for nm, t in ex["contacts"].items():
        r = rows[t]
        at[nm] = {k: v for k, v in r.items() if k != "frame"}
    # the blow that decides it: how deep it went in, and the bash/parry touch
    ta_s = ex["contacts"]
    rep_extra = {}
    if "stab" in ta_s:
        t = ta_s["stab"]
        _b, vd = dfn.board_skin(t)
        rep_extra["stab_depth_m"] = round(depth_at(att.tip(t), turned(vd, off), +1) or -1, 4)
    if "counter" in ta_s:
        t = ta_s["counter"]
        _b, va = att.board_skin(t)
        rep_extra["counter_depth_m"] = round(depth_at(turned(dfn.tip(t), off)[0], va, -1) or -1, 4)
    if "bash_board_on_board" in ta_s:
        r = rows[ta_s["bash_board_on_board"]]
        g = [v for v in (r["boards"], r["att_board_def_body"]) if v is not None]
        rep_extra["bash_gap_m"] = min(g) if g else None
        if not g or min(g) > 0.06:
            fails.append(f"the umbo does not reach him (gap {rep_extra['bash_gap_m']})")
    if "rim_on_blade" in ta_s:
        lo = [(r["frame"], r["point_a_to_def_board"]) for r in rows[ta_s["rim_on_blade"] - 6: ta_s["rim_on_blade"] + 3]
              if r["point_a_to_def_board"] is not None]
        rep_extra["rim_to_point_min_m"] = min(lo, key=lambda x: x[1]) if lo else None
        if not lo or min(v for _, v in lo) > 0.06:
            fails.append("the rim does not meet the blade")
    if "attacker_point_on_board" in ta_s:
        rep_extra["point_to_board_m"] = rows[ta_s["attacker_point_on_board"]]["point_a_to_def_board"]
    for k in ("stab_depth_m", "counter_depth_m"):
        if k in rep_extra and not (0.0 <= rep_extra[k] <= 0.12):
            fails.append(f"{k} {rep_extra[k]} (the point should be 0-12 cm in)")
    sync = {"exchange": name, "label": ex["label"], "fps": FPS,
            "attacker": [{"clip": f"male/{c}", "start_frame": s} for c, s in ex["att"]],
            "defender": [{"clip": f"male/{c}", "start_frame": s} for c, s in ex["dfn"]],
            "victim_offset_m": [round(off[0], 4), round(off[1], 4)], "victim_yaw_deg": 180.0,
            "sync_distance_m": round(float(math.hypot(*off)), 4),
            "contact_frames": ex["contacts"], "frames": max(att.end, dfn.end) + 1,
            "space": "glTF body space of the attacker at his first clip's first frame: +X his left, +Z forward",
            "notes": ["Frames are on one clock from the attacker's first clip's frame 0. Each man plays his clips "
                      "from start_frame and holds reen_guard_k between them.",
                      "The defender stands at victim_offset_m facing the attacker (turned victim_yaw_deg)."]}
    rep = {"ok": not fails, "fails": fails, "offset_m": sync["victim_offset_m"], "worst": worst,
           "at_contacts": at, **rep_extra, "per_frame": rows}
    path = os.path.join(CLIPS, f"{name}_sync.json")
    for p in (path, path[:-5] + ".FAILED.json"):
        if os.path.exists(p):
            os.remove(p)
    with open(path if not fails else path[:-5] + ".FAILED.json", "w", encoding="utf-8") as fh:
        json.dump(sync, fh, indent=1)
    with open(os.path.join(PREV, f"{name}_pair_check.json"), "w", encoding="utf-8") as fh:
        json.dump({"sync": sync, "check": rep}, fh, indent=1, default=str)
    print("EXCHANGE:", name, "OK" if not fails else "FAIL", fails, "offset", sync["victim_offset_m"],
          {k: v for k, v in rep_extra.items()}, "worst", worst, flush=True)
    return rep


if __name__ == "__main__":
    argv = sys.argv[1:]
    only = argv[argv.index("--only") + 1] if "--only" in argv else "all"
    if only in ("all", "parry_counter_clip"):
        parry_counter()
    if only in ("all", "exchanges"):
        want = argv[argv.index("--ex") + 1].split(",") if "--ex" in argv else list(EX)
        for nm in want:
            exchange(nm)
