"""0.45: the pose library as data.

A named pose is a JSON file `poses/<culture>/<name>.json`: every joint of the game's body.glb as a
local glTF TRS (q = [x, y, z, w], p, s), the same space as the studio's "rvc-studio/frames"
references, plus where it came from (`source`) and why it looks the way it does (`notes`). A culture
also has `poses/<culture>/carriage.json`: stance width and depth, trunk lean, how the shield is
held (`fist` or `forearm` porpax), which pose is the base of which state.

Everything here is numpy on gamepack.Body (no Blender): extract a pose from a clip, measure it,
move the hips over the spot in the line, put a hand somewhere (two-bone IK with the limits of
joint_limits.gd), and check that a clip starts and ends on its named pose (`check_ends`): the tool
refuses a clip whose ends are off it.
"""
import json
import math
import os

import numpy as np

from . import gamepack as gp

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "poses")
FORMAT = "cascadeur-lite/pose"
SPACE = "glTF of game_body/body.glb: +Y up, character faces +Z, metres; q = [x,y,z,w] local to parent, p = local translation"
# the game's acceptance on the seam to a base pose is 3 cm; the pack's own clips are blended onto it
# exactly, so the pack refuses anything over 1 mm (export rounding)
SEAM_GAME_M = 0.03
SEAM_PACK_M = 0.001
ROOT_DRIFT_M = 0.01          # hips first vs last frame (horizontal) of a once-clip that has no move_end
ARM = {"R": ("RightArm", "RightForeArm", "RightHand_d", "RightHand"),
       "L": ("LeftArm", "LeftForeArm_d", "LeftHand_d", "LeftHand")}
FINGERS = ("Index", "Middle", "Ring", "Pinky", "Thumb")


# --------------------------------------------------------------------------- files
def path(culture, name):
    return os.path.join(DIR, culture, name + ".json")


def names(culture):
    d = os.path.join(DIR, culture)
    return sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json") and f != "carriage.json") if os.path.isdir(d) else []


def load(culture, name=None):
    """load("roman", "reen_guard_k") or load("roman/reen_guard_k") -> the pose dict."""
    if name is None:
        culture, name = culture.split("/", 1)
    with open(path(culture, name), encoding="utf-8") as fh:
        P = json.load(fh)
    if P.get("format") != FORMAT:
        raise ValueError(f"{path(culture, name)}: not a {FORMAT} file")
    return P


def carriage(culture):
    with open(os.path.join(DIR, culture, "carriage.json"), encoding="utf-8") as fh:
        return json.load(fh)


def save(P, culture=None):
    culture = culture or P["culture"]
    os.makedirs(os.path.join(DIR, culture), exist_ok=True)
    out = path(culture, P["name"])
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(P, fh, indent=1)
    return out


def resolve(ref, culture="roman"):
    """A pose dict from a dict, 'culture/name' or a name in `culture`."""
    if isinstance(ref, dict):
        return ref
    return load(ref) if "/" in ref else load(culture, ref)


# --------------------------------------------------------------------------- pose <-> body
def joints(body):
    """The skeleton nodes a pose stores: the skin's joints and whatever hangs under the hips."""
    js = {body.j["nodes"][i].get("name", "") for i in body.joints}
    js |= body.descendants("Hips")
    return sorted(n for n in js if n)


def from_locals(body, loc):
    out = {}
    for n in joints(body):
        t, q, s = loc[body.names[n]]
        out[n] = {"q": [round(float(x), 6) for x in gp._n(q)], "p": [round(float(x), 5) for x in t],
                  "s": [round(float(x), 6) for x in s]}
    return out


def locals_of(body, P):
    """Body locals (list per node of [t, q, s]) with the pose's bones; nodes it lacks stay at rest."""
    loc = [list(x) for x in body.base]
    for n, v in P["bones"].items():
        i = body.names.get(n)
        if i is None:
            continue
        s = v.get("s", [1.0, 1.0, 1.0])
        s = [s] * 3 if isinstance(s, (int, float)) else s
        loc[i] = [np.array(v["p"], float), gp._n(np.array(v["q"], float)), np.array(s, float)]
    return loc


def globals_of(body, loc):
    g = [None] * len(body.j["nodes"])
    for i in body.order:
        m = gp.trs(*loc[i])
        g[i] = g[body.par[i]] @ m if i in body.par else m
    return g


def from_clip(body, clip_glb, frame=0, name="", culture="roman", **meta):
    """The pose at frame `frame` (0-based, 30 fps) of a clip GLB on the body."""
    clip = gp.Clip(clip_glb, body)
    loc = body.locals_at(clip, frame / gp.FPS)
    P = new(name, culture, **meta)
    P["bones"] = from_locals(body, loc)
    return P


def new(name, culture="roman", **meta):
    P = {"format": FORMAT, "version": 1, "name": name, "culture": culture, "space": SPACE}
    P.update(meta)
    P.setdefault("bones", {})
    return P


def skin(body, P):
    return body.skin(globals_of(body, locals_of(body, P)))


# --------------------------------------------------------------------------- measures
def measures(body, P):
    """What the carriage block is made of: stance width/depth, hips height, trunk lean, hands."""
    g = globals_of(body, locals_of(body, P))
    at = lambda n: g[body.names[n]][:3, 3]
    L, R, H = at("LeftFoot"), at("RightFoot"), at("Hips")
    up = at("Neck") - H
    lean = math.degrees(math.atan2(up[2], up[1]))
    side = math.degrees(math.atan2(up[0], up[1]))
    rel = lambda n: [round(float(x), 3) for x in (at(n) - H * np.array([1.0, 0.0, 1.0]))]
    return {"stance_width_m": round(float(abs(L[0] - R[0])), 3),
            "stance_depth_m": round(float(L[2] - R[2]), 3),          # + : left foot forward
            "hips_height_m": round(float(H[1]), 3),
            "trunk_lean_deg": round(lean, 1),                        # + : forward
            "trunk_side_deg": round(side, 1),
            "hand_L": rel("LeftHand"), "hand_R": rel("RightHand"),   # x, height, z (forward) about the hips
            "hips_xz": [round(float(H[0]), 3), round(float(H[2]), 3)]}


def place_hips(body, P, xz=(-0.002, 0.007)):
    """Move the pose over the spot in the line: the hips' x/z (glTF) to `xz` (rest: over the origin)."""
    loc = locals_of(body, P)
    g = globals_of(body, loc)
    i = body.names["Hips"]
    want = g[i][:3, 3].copy()
    want[0], want[2] = xz
    pg = g[body.par[i]] if i in body.par else np.eye(4)
    loc[i][0] = (np.linalg.inv(pg) @ np.append(want, 1.0))[:3]
    P = dict(P)
    P["bones"] = from_locals(body, loc)
    return P


def copy_bones(P, src, bone_names):
    P = dict(P)
    P["bones"] = dict(P["bones"])
    for n in bone_names:
        if n in src["bones"]:
            P["bones"][n] = dict(src["bones"][n])
    return P


def finger_bones(side):
    s = "Left" if side == "L" else "Right"
    return [f"mixamorig:{s}Hand{f}{k}" for f in FINGERS for k in (1, 2, 3)]


# --------------------------------------------------------------------------- an arm to a target
def _set_global_rot(body, loc, g, i, R):
    pg = g[body.par[i]][:3, :3] if i in body.par else np.eye(3)
    loc[i][1] = gp.mat_quat(gp._ortho(gp._ortho(pg).T @ R))


def _rot_between(a, b):
    return gp.quat_mat(gp._arc(gp._n(a), gp._n(b)))


def _elbow_q(limits, bone, flex, twist):
    """Local rotation of an elbow with flex/twist (deg) and no sideways bend: a pure hinge."""
    J = limits.J[bone]
    d2 = limits._unproj(J, math.radians(flex), 0.0)
    d_rest = gp._n(gp.q_rot(J["rest"], J["c"]))
    return gp._n(gp.q_mul(gp.q_mul(gp.q_axis(d2, math.radians(twist)), gp._arc(d_rest, d2)), J["rest"]))


def reach(body, P, side, pos, rot=None, pole=None, limits=None, rolls=range(-180, 180, 10),
          twists=range(-90, 91, 10), w_pole=40.0):
    """Two-bone IK of an arm so the wrist is at `pos` (glTF, body space) and, if given, the hand's
    global rotation is `rot` (3x3). The elbow is a pure hinge (no sideways bend, joint_limits.gd's
    elbow axes); the upper arm's roll about shoulder->wrist and the forearm's twist are searched for
    the least over the arm's limits, the elbow kept near where it was (or near `pole`).
    Returns (pose, report)."""
    limits = limits or gp.Limits(body)
    up_n, fa_n, wr_n, hd_n = ARM[side]
    loc0 = locals_of(body, P)
    g0 = globals_of(body, loc0)
    iu, ifa, iw, ih = (body.names[n] for n in (up_n, fa_n, wr_n, hd_n))
    S, E0 = g0[iu][:3, 3].copy(), g0[ifa][:3, 3].copy()
    PE = np.asarray(pole, float) if pole is not None else E0
    T = np.asarray(pos, float)
    hand_local = gp._ortho(g0[iw][:3, :3]).T @ gp._ortho(g0[ih][:3, :3])
    tw0 = limits.angles(fa_n, loc0[ifa][1])[2]

    def dist_for(fl, tw):
        L = [list(x) for x in loc0]
        L[ifa][1] = _elbow_q(limits, fa_n, fl, tw)
        g = globals_of(body, L)
        return float(np.linalg.norm(g[iw][:3, 3] - S)), L

    want = float(np.linalg.norm(T - S))
    best = None
    for tw in (twists if rot is not None else (tw0,)):
        lo, hi = 0.0, limits.J[fa_n]["lim"][0]
        if dist_for(lo, tw)[0] < want:
            fl = lo
        elif dist_for(hi, tw)[0] > want:
            fl = hi
        else:
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                if dist_for(mid, tw)[0] > want:
                    lo = mid
                else:
                    hi = mid
            fl = 0.5 * (lo + hi)
        _, L1 = dist_for(fl, tw)
        g1 = globals_of(body, L1)
        _set_global_rot(body, L1, g1, iu, _rot_between(g1[iw][:3, 3] - S, T - S) @ g1[iu][:3, :3])
        g1 = globals_of(body, L1)
        ax = gp._n(T - S)
        for r in rolls:
            L2 = [list(x) for x in L1]
            _set_global_rot(body, L2, g1, iu, gp.quat_mat(gp.q_axis(ax, math.radians(r))) @ g1[iu][:3, :3])
            g2 = globals_of(body, L2)
            if rot is not None:
                _set_global_rot(body, L2, g2, iw, np.asarray(rot, float) @ hand_local.T)
            over = sum(limits.excess(n, L2[body.names[n]][1]) ** 2 for n in (up_n, fa_n, wr_n) if n in limits.J)
            cost = over + w_pole * float(np.sum((g2[ifa][:3, 3] - PE) ** 2)) * 100.0
            if best is None or cost < best[0]:
                best = (cost, L2, fl, tw, r)
    _, loc, fl, tw, r = best
    g = globals_of(body, loc)
    rep = {"wrist_error_mm": round(1000 * float(np.linalg.norm(g[iw][:3, 3] - T)), 1), "elbow_flex_deg": round(fl, 1),
           "forearm_twist_deg": tw, "upper_arm_roll_deg": r,
           "elbow_moved_mm": round(1000 * float(np.linalg.norm(g[ifa][:3, 3] - E0)), 1),
           "over_deg": {n: round(limits.excess(n, loc[body.names[n]][1]), 1) for n in (up_n, fa_n, wr_n) if n in limits.J}}
    P = dict(P)
    P["bones"] = from_locals(body, loc)
    return P, rep


# --------------------------------------------------------------------------- the ends check
def seam_m(body, clip, t, P_skin):
    V = body.skin(body.globals(clip, t))
    return float(np.linalg.norm(V - P_skin, axis=1).max())


def base_of(extras):
    """The clip's named base pose(s) from its extras: {"start": name|None, "end": name|None}."""
    b = (extras or {}).get("base_pose")
    if b is None:
        return None
    if isinstance(b, str):
        return {"start": b, "end": b}
    return {"start": b.get("start"), "end": b.get("end")}


def check_ends(clip_glb, body_glb_or_body, start=None, end=None, tol=SEAM_PACK_M, culture="roman", body=None):
    """Is the clip's first frame `start` and its last frame `end` (pose names or dicts; None: not
    checked)? Without names, they come from the clip's extras.base_pose. Also the hips' horizontal
    drift first vs last for a once-clip without extras.move_end. Returns {"ok", "fails", ...}."""
    body = body or (body_glb_or_body if isinstance(body_glb_or_body, gp.Body) else gp.Body(body_glb_or_body))
    clip = gp.Clip(clip_glb, body)
    rep, fails = {}, []
    if start is None and end is None:
        b = base_of(clip.extras)
        if b is None:
            if clip.extras.get("once"):
                fails.append("once-clip without a named base pose (extras.base_pose)")
            return {"ok": not fails, "fails": fails}
        start, end = b["start"], b["end"]
    t_last = clip.times()[-1]
    for key, ref, t in (("start", start, 0.0), ("end", end, t_last)):
        if ref is None:
            continue
        P = resolve(ref, culture)
        Ps = skin(body, P)
        # 0.49: a clip that ends displaced (extras.move_end, metres in body space) ends on its pose
        # moved by that much: the game moves the soldier there
        me = clip.extras.get("move_end")
        if isinstance(me, (int, float)):   # older clips (march_stop_draw) give metres forward only
            me = [0.0, float(me)]
        if key == "end" and me:
            Ps = Ps + np.array([float(me[0]), 0.0, float(me[-1])])[None]
            rep["end_moved_m"] = [round(float(me[0]), 4), round(float(me[-1]), 4)]
        s = seam_m(body, clip, t, Ps)
        rep[f"{key}_pose"] = P["name"]
        rep[f"{key}_seam_mm"] = round(1000 * s, 2)
        if s > tol:
            fails.append(f"{key} {1000 * s:.1f} mm off its pose {P['name']} (limit {1000 * tol:.0f} mm)")
    if clip.extras.get("once") and "move_end" not in clip.extras and start is not None and end is not None:
        h0 = body.globals(clip, 0.0)[body.names["Hips"]][:3, 3]
        h1 = body.globals(clip, t_last)[body.names["Hips"]][:3, 3]
        drift = float(np.hypot(h1[0] - h0[0], h1[2] - h0[2]))
        rep["root_drift_mm"] = round(1000 * drift, 1)
        if drift > ROOT_DRIFT_M:
            fails.append(f"hips {1000 * drift:.0f} mm off the spot first vs last frame (no extras.move_end)")
    rep["ok"], rep["fails"] = not fails, fails
    return rep


def main(argv=None):
    """python -m cascadeur_lite.poses check CLIP.glb BODY.glb [--start NAME] [--end NAME] [--tol M]"""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "measure", "list"))
    ap.add_argument("args", nargs="*")
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--culture", default="roman")
    ap.add_argument("--tol", type=float, default=SEAM_PACK_M)
    a = ap.parse_args(argv)
    if a.cmd == "list":
        print(json.dumps({"culture": a.culture, "poses": names(a.culture)}))
        return 0
    if a.cmd == "measure":
        body = gp.Body(a.args[0])
        for n in a.args[1:] or names(a.culture):
            print(n, json.dumps(measures(body, resolve(n, a.culture))))
        return 0
    rep = check_ends(a.args[0], a.args[1], a.start, a.end, tol=a.tol, culture=a.culture)
    print(json.dumps(rep))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())


# --------------------------------------------------------------------------- 0.45: aim a held item
def aim_item(clip_glb, body, item, model_glb, contact, target, side="R", n_in=8, n_out=8,
             point_y=0.0, along="shoulder", limits=None, clear_skin=True, out_glb=None, cone=40, cone_step=10):
    """Re-reach one arm of an exported clip so the point of the item in its hand (the model's
    y = point_y end, seated by the game's rule) passes through `target` (glTF, body space) on frame
    `contact` (0-based), the blade along the line from the shoulder; eased in over n_in frames and
    out over n_out. The arm is the hinge-elbow IK above (`reach`: forearm twist and upper-arm roll
    searched for the least over the limits), so the elbow stays a hinge. With clear_skin the wrist
    is also moved straight away from the spine, as little as needed, while the item is in the skin.
    The clip GLB is rewritten in place (or to out_glb). Returns a report."""
    limits = limits or gp.Limits(body)
    up_n, fa_n, wr_n, hd_n = ARM[side]
    pts = gp.model_points(model_glb)
    xf = gp.prop_xf(item, pts.min(0), pts.max(0))
    sample = pts[::max(1, len(pts) // 400)]
    keep = ~gp.skin_skip_mask(body, gp.ITEMS[item]["socket"])
    sock = gp.ITEMS[item]["socket"]
    j, b = gp.read_glb(clip_glb)
    an = j["animations"][0]
    by = {}
    for ch in an["channels"]:
        if ch["target"]["path"] == "rotation":
            by[j["nodes"][ch["target"]["node"]].get("name", "")] = an["samplers"][ch["sampler"]]
    Q = {n: gp.accessor(j, b, by[n]["output"]).astype(float) for n in (up_n, fa_n, wr_n)}
    n_frames = len(Q[up_n])
    Tt = np.asarray(target, float)
    rep = {"frames": [], "tip_before": None, "tip_after": None, "in_skin_mm": {}}

    def tip_of(g):
        G = g[body.names[sock]] @ xf
        return (G @ np.array([0.0, point_y, 0.0, 1.0]))[:3], G

    prev_pole = None
    for k in range(max(1, contact - n_in), min(n_frames - 1, contact + n_out + 1)):
        u_ = (k - (contact - n_in)) / n_in if k <= contact else 1.0 - (k - contact) / n_out
        w = 0.5 * (1 - math.cos(math.pi * max(0.0, min(1.0, u_))))
        if w < 1e-3:
            continue
        P = from_clip(body, clip_glb, k)
        loc0 = locals_of(body, P)
        g0 = globals_of(body, loc0)
        T, G = tip_of(g0)
        if k == contact:
            rep["tip_before"] = [round(float(x), 3) for x in T]
        Rh = gp._ortho(g0[body.names[hd_n]][:3, :3])
        Rw = gp._ortho(g0[body.names[wr_n]][:3, :3])
        h = g0[body.names[hd_n]][:3, 3]
        wpos = g0[body.names[wr_n]][:3, 3]
        s = g0[body.names[up_n]][:3, 3]
        hilt = (G @ np.array([0.0, pts[:, 1].max() if point_y == 0.0 else 0.0, 0.0, 1.0]))[:3]
        bl = gp._n(T - hilt)
        uu = gp._n(Tt - s) if along == "shoulder" else bl
        bn = gp._n(bl * (1 - w) + uu * w)
        R = gp.quat_mat(gp._arc(bl, bn))
        Rn = R @ Rh
        Tg = T + w * (Tt - T)
        # wrist place that puts the tip at Tg with the hand turned Rn (the hand's offset from the
        # wrist turns with it)
        w_from_tip = R @ (wpos - T)
        wrist = Tg + w_from_tip
        away = h - s
        sp = g0[body.names["Spine1"]][:3, 3]
        away = h - sp
        away[1] = 0.0
        away = gp._n(away) if np.linalg.norm(away) > 1e-4 else np.array([-1.0 if side == "R" else 1.0, 0, 0])
        if along == "shoulder" and cone:    # the blade's line within `cone` deg of shoulder->target:
            yax = gp._n(np.cross(bn, [0.0, 1.0, 0.0]))     # the one the wrist bears best
            xax = gp._n(np.cross(yax, bn))
            rb = None
            for a1 in range(-cone, cone + 1, cone_step):
                for a2 in range(-cone, cone + 1, cone_step):
                    Rc = gp.quat_mat(gp.q_axis(xax, math.radians(a2 * w))) @ gp.quat_mat(gp.q_axis(yax, math.radians(a1 * w)))
                    P2, r2 = reach(body, P, side, Tg + Rc @ (wrist - Tg), Rc @ Rn, limits=limits, pole=prev_pole,
                                   rolls=range(-90, 91, 30), twists=range(-90, 91, 15))
                    c_ = sum(v * v for v in r2["over_deg"].values()) + 0.05 * (a1 * a1 + a2 * a2) \
                        + 4e3 * (r2["wrist_error_mm"] / 1000.0) ** 2
                    if rb is None or c_ < rb[0]:
                        rb = (c_, Rc, a1, a2)
            wrist = Tg + rb[1] @ (wrist - Tg)
            Rn = rb[1] @ Rn
        if along in ("wrist", "neutral"):   # the hand keeps a turn on the forearm (the clip's wrist, or
            Rn = None                       # eased to the wrist's neutral): the wrist place is iterated
            if along == "neutral":          # until the point is at Tg
                L_ = locals_of(body, P)
                qa = gp._n(np.asarray(L_[body.names[wr_n]][1], float))
                qb = gp._n(np.asarray(limits.J[wr_n]["rest"], float))
                if float(qa @ qb) < 0:
                    qb = -qb
                L_[body.names[wr_n]][1] = gp._n(qa * (1 - w) + qb * w)
                P = dict(P)
                P["bones"] = from_locals(body, L_)
                T, _G = tip_of(globals_of(body, L_))
                wpos = globals_of(body, L_)[body.names[wr_n]][:3, 3]
                Tg = T + w * (Tt - T)
        best = None
        for push in ((0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12) if clear_skin else (0.0,)):
            if Rn is None:
                wt = wpos + (Tg - T)
                for _it in range(6):
                    P2, r2 = reach(body, P, side, wt + away * push, None, limits=limits, pole=prev_pole)
                    T2_, _ = tip_of(globals_of(body, locals_of(body, P2)))
                    if np.linalg.norm(T2_ - Tg) < 0.005:
                        break
                    wt = wt + (Tg - T2_)
            else:
                P2, r2 = reach(body, P, side, wrist + away * push, Rn, limits=limits,
                               pole=prev_pole, rolls=range(-90, 91, 10), twists=range(-90, 91, 10))
            g2 = globals_of(body, locals_of(body, P2))
            dep = 0.0
            if clear_skin:
                G2 = g2[body.names[sock]] @ xf
                X = sample @ G2[:3, :3].T + G2[:3, 3]
                V = body.skin(g2)
                dep, _pi, _vi = gp.skin_depth(V, gp.vertex_normals(V, body.tris), X, keep=keep)
            over = sum(v * v for v in r2["over_deg"].values())
            cost = over + 4e5 * max(0.0, dep - 0.005) ** 2 + 200.0 * push
            if best is None or cost < best[0]:
                best = (cost, P2, r2, dep, push, g2)
            if dep <= 0.005:
                break
        _c, P2, r2, dep, push, g2 = best
        prev_pole = g2[body.names[fa_n]][:3, 3]
        loc2 = locals_of(body, P2)
        for n in (up_n, fa_n, wr_n):
            q = gp._n(np.asarray(loc2[body.names[n]][1], float))
            if float(q @ Q[n][k]) < 0:
                q = -q
            Q[n][k] = q
        T2, _G2 = tip_of(g2)
        if k == contact:
            rep["tip_after"] = [round(float(x), 3) for x in T2]
        rep["frames"].append({"frame": k, "w": round(w, 3), "wrist_error_mm": r2["wrist_error_mm"],
                              "over_deg": r2["over_deg"], "pushed_m": push, "in_skin_mm": round(1000 * dep, 1)})
    for n in (up_n, fa_n, wr_n):
        gp._write_accessor(j, b, by[n]["output"], Q[n])
    gp.write_glb(out_glb or clip_glb, j, b)
    return rep


def hold_hand(clip_glb, body, side, frames, ref=0, rel="Hips", ease=3, limits=None, out_glb=None):
    """0.45 (impact): the hand of `side` keeps on `frames` the place and turn it has on frame `ref`
    relative to bone `rel` (the shield stays where it was in front while the trunk recoils behind
    it). The arm is re-reached with the hinge-elbow IK; the first and last `ease` frames of the
    span blend from the clip's own hand. The clip GLB is rewritten. Returns a report."""
    limits = limits or gp.Limits(body)
    up_n, fa_n, wr_n, hd_n = ARM[side]
    j, b = gp.read_glb(clip_glb)
    an = j["animations"][0]
    by = {}
    for ch in an["channels"]:
        if ch["target"]["path"] == "rotation":
            by[j["nodes"][ch["target"]["node"]].get("name", "")] = an["samplers"][ch["sampler"]]
    Q = {n: gp.accessor(j, b, by[n]["output"]).astype(float) for n in (up_n, fa_n, wr_n)}
    g_ref = globals_of(body, locals_of(body, from_clip(body, clip_glb, ref)))
    Hr = np.asarray(g_ref[body.names[rel]], float)
    Wr = np.asarray(g_ref[body.names[wr_n]], float)
    Hd = np.asarray(g_ref[body.names[hd_n]], float)
    rel_w = np.linalg.inv(Hr) @ Wr
    rel_h = np.linalg.inv(Hr) @ Hd
    frames = sorted(frames)
    rep = {"frames": {}}
    prev_pole = None
    for k in frames:
        e = min(1.0, (k - frames[0] + 1) / float(ease + 1), (frames[-1] - k + 1) / float(ease + 1))
        w = 0.5 * (1 - math.cos(math.pi * e))
        P = from_clip(body, clip_glb, k)
        g0 = globals_of(body, locals_of(body, P))
        if prev_pole is None:               # the clip's own elbow side to start from
            prev_pole = g0[body.names[fa_n]][:3, 3]
        H = np.asarray(g0[body.names[rel]], float)
        tw = (H @ rel_w)[:3, 3]
        th = H @ rel_h
        cur = g0[body.names[wr_n]][:3, 3]
        Rcur = gp._ortho(g0[body.names[hd_n]][:3, :3])
        Rt = gp._ortho(th[:3, :3])
        qa, qb = gp.mat_quat(Rcur), gp.mat_quat(Rt)
        if float(qa @ qb) < 0:
            qb = -qb
        Rn = gp.quat_mat(gp._n(qa * (1 - w) + qb * w))
        pos = cur + w * (tw - cur)
        P2, r2 = reach(body, P, side, pos, Rn, limits=limits, pole=prev_pole,
                       rolls=range(-90, 91, 10), twists=range(-90, 91, 10))
        g2 = globals_of(body, locals_of(body, P2))
        prev_pole = g2[body.names[fa_n]][:3, 3]
        loc2 = locals_of(body, P2)
        for n in (up_n, fa_n, wr_n):
            q = gp._n(np.asarray(loc2[body.names[n]][1], float))
            if float(q @ Q[n][k]) < 0:
                q = -q
            Q[n][k] = gp._n(Q[n][k] * (1 - w) + q * w)      # the ease is on the joints too
        rep["frames"][k] = {"w": round(w, 2), "wrist_error_mm": r2["wrist_error_mm"], "over_deg": r2["over_deg"]}
    for n in (up_n, fa_n, wr_n):
        gp._write_accessor(j, b, by[n]["output"], Q[n])
    gp.write_glb(out_glb or clip_glb, j, b)
    return rep


def retract_arm(clip_glb, body, side, k0, k1, back=0.22, out_side=0.10, rel="Hips", limits=None, out_glb=None):
    """0.45 (the overhead stab): once the point is in (frame k0), the hand draws back along the blade
    and out to the side, then down to where the clip has it on frame k1 (the template's cut swept the
    blade down across the scutum to the ground). Wrist and hand are carried relative to `rel` (the
    trunk keeps its own motion): the path is a bezier from the k0 wrist through a point `back` m
    behind it along the blade and `out_side` m out (+x for the left hand, -x for the right), to the
    k1 wrist; the hand's turn is slerped. The arm is the hinge-elbow IK. The clip GLB is rewritten."""
    limits = limits or gp.Limits(body)
    up_n, fa_n, wr_n, hd_n = ARM[side]
    j, b = gp.read_glb(clip_glb)
    an = j["animations"][0]
    by = {}
    for ch in an["channels"]:
        if ch["target"]["path"] == "rotation":
            by[j["nodes"][ch["target"]["node"]].get("name", "")] = an["samplers"][ch["sampler"]]
    Q = {n: gp.accessor(j, b, by[n]["output"]).astype(float) for n in (up_n, fa_n, wr_n)}

    def rel_of(k):
        g = globals_of(body, locals_of(body, from_clip(body, clip_glb, k)))
        Hi = np.linalg.inv(np.asarray(g[body.names[rel]], float))
        return g, Hi @ np.asarray(g[body.names[wr_n]], float), Hi @ np.asarray(g[body.names[hd_n]], float)

    g0, W0, H0 = rel_of(k0)
    _g1, W1, H1 = rel_of(k1)
    item_axis = gp._n(H0[:3, :3] @ np.array([0.0, -1.0, 0.0]))    # the hand's -y: toward the blade's point
    p0, p1 = W0[:3, 3], W1[:3, 3]
    ctrl = p0 - back * item_axis + np.array([(-1.0 if side == "R" else 1.0) * out_side, 0.0, 0.0])
    qa, qb = gp.mat_quat(gp._ortho(H0[:3, :3])), gp.mat_quat(gp._ortho(H1[:3, :3]))
    if float(qa @ qb) < 0:
        qb = -qb
    prev_pole = g0[body.names[fa_n]][:3, 3]
    rep = {"frames": {}}
    for k in range(k0 + 1, k1):
        u = (k - k0) / float(k1 - k0)
        w = u * u * (3 - 2 * u)
        pr = (1 - w) ** 2 * p0 + 2 * (1 - w) * w * ctrl + w * w * p1
        qr = gp._n(qa * (1 - w) + qb * w)
        P = from_clip(body, clip_glb, k)
        g = globals_of(body, locals_of(body, P))
        Hm = np.asarray(g[body.names[rel]], float)
        pos = Hm[:3, :3] @ pr + Hm[:3, 3]
        Rn = gp._ortho(Hm[:3, :3]) @ gp.quat_mat(qr)
        P2, r2 = reach(body, P, side, pos, Rn, limits=limits, pole=prev_pole,
                       rolls=range(-90, 91, 10), twists=range(-90, 91, 10))
        g2 = globals_of(body, locals_of(body, P2))
        prev_pole = g2[body.names[fa_n]][:3, 3]
        loc2 = locals_of(body, P2)
        for n in (up_n, fa_n, wr_n):
            q = gp._n(np.asarray(loc2[body.names[n]][1], float))
            if float(q @ Q[n][k]) < 0:
                q = -q
            Q[n][k] = q
        rep["frames"][k] = {"wrist_error_mm": r2["wrist_error_mm"], "over_deg": r2["over_deg"]}
    for n in (up_n, fa_n, wr_n):
        gp._write_accessor(j, b, by[n]["output"], Q[n])
    gp.write_glb(out_glb or clip_glb, j, b)
    return rep


LEG_CHAINS = (("LeftUpLeg", "LeftLeg", "LeftFoot"), ("RightUpLeg", "RightLeg", "RightFoot"))


def hinge_legs(body, limits, loc, margin=1.0, legs=LEG_CHAINS, keep=0.02):
    """0.55: each leg re-solved as a hinge with the ankle and the foot kept where they are (both
    global). The thigh is turned so the knee's own flexion axis (joint table: normal of n0 and f)
    is square to the hip-knee-ankle plane and the shin bends in that plane only (no sideways knee,
    no knee bent backward); the shin's twist is the one in the table that suits the ankle best.
    The knee's swivel about the hip-ankle line is searched: least hip + knee + ankle excess, then
    nearest the knee's current side (keep: cost per degree of swivel)."""
    for u, k, f in legs:
        if u not in body.names or k not in limits.J:
            continue
        iu, ik, i_f = body.names[u], body.names[k], body.names[f]
        g = globals_of(body, loc)
        H, K, A = g[iu][:3, 3], g[ik][:3, 3], g[i_f][:3, 3]
        Fg = gp._ortho(g[i_f][:3, :3])
        Pg = gp._ortho(g[body.par[iu]][:3, :3]) if iu in body.par else np.eye(3)
        Rcur = gp._ortho(g[iu][:3, :3])
        l1 = float(np.linalg.norm(K - H))
        l2 = float(np.linalg.norm(A - K))
        J = limits.J[k]
        p_l = gp._n(np.asarray(loc[ik][0], float))
        h_l = np.cross(J["n0"], J["f"])
        h_l = gp._n(h_l - p_l * h_l.dot(p_l))
        d_vec = A - H
        d = float(np.clip(np.linalg.norm(d_vec), abs(l1 - l2) + 1e-4, l1 + l2 - 1e-9))
        uu = gp._n(d_vec)
        pole = (K - H) - ((K - H) @ uu) * uu
        if np.linalg.norm(pole) < 0.01:
            fwd = Pg @ np.array([0.0, 0.0, 1.0])
            pole = fwd - (fwd @ uu) * uu
        vv0 = gp._n(pole)
        ca = float(np.clip((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d), -1, 1))
        sa = math.sqrt(max(0.0, 1 - ca * ca))
        At = H + d * uu
        tm = math.radians(max(0.0, J["lim"][4] - margin))
        tw0 = limits.decompose(k, loc[ik][1])[2]
        tws = sorted(set([min(max(tw0, -tm), tm)] + [tm * x for x in (-1, -0.5, 0.0, 0.5, 1)]))

        def solve(a):
            vv = gp.quat_mat(gp.q_axis(uu, math.radians(a))) @ vv0
            Kn = H + l1 * (ca * uu + sa * vv)
            a_w = gp._n(Kn - H)
            ds = gp._n(At - Kn)
            hw = np.cross(a_w, ds)
            if np.linalg.norm(hw) < 1e-4:
                hw = Rcur @ h_l
            hw = gp._n(hw - a_w * hw.dot(a_w))
            Rt = np.column_stack([a_w, hw, np.cross(a_w, hw)]) @ np.column_stack([p_l, h_l, np.cross(p_l, h_l)]).T
            q_u = gp.mat_quat(gp._ortho(Pg.T @ Rt))
            ex_u = limits.excess(u, q_u) if u in limits.J else 0.0
            fl, ab = limits._proj(J, Rt.T @ ds)
            bt = None
            for tw in tws:
                q_k = limits.compose(k, fl, ab, tw)
                q_f = gp.mat_quat(gp._ortho((Rt @ gp.quat_mat(q_k)).T @ Fg))
                c = (limits.excess(f, q_f) if f in limits.J else 0.0) + limits.excess(k, q_k) + 0.01 * abs(tw - tw0)
                if bt is None or c < bt[0]:
                    bt = (c, q_k, q_f)
            return (ex_u + bt[0] + keep * abs(a), q_u, bt[1], bt[2], a)
        best = min((solve(a) for a in range(-180, 180, 10)), key=lambda r: r[0])
        best = min([best] + [solve(a) for a in range(best[4] - 9, best[4] + 10)], key=lambda r: r[0])
        _c, q_u, q_k, q_f, _a = best
        loc[iu][1] = np.asarray(q_u, float)
        loc[ik][1] = np.asarray(q_k, float)
        loc[i_f][1] = np.asarray(q_f, float)
    return loc
