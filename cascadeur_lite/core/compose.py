"""0.39: a clip from a few phases (no Blender needed), see api.compose_clip.

A phase is a dict at a frame:
  frame            the frame it is reached on (phases in order, the first is the clip's start)
  pose             a library pose name (poses_legionary.json; a combat pose comes as combat_idle's
                   frame 1, a pose with "stand": true as it is, feet planted), a pose dict
                   ({"p", "pole"}, root space, 0.9 m leg), {"doc": doc, "frame": f} (a frame of
                   another doc, world, rig scale) or {"p", "pole", "space": "rig"} (world, rig
                   scale; api passes the rig's current pose like that). No pose: the last
                   phase's body, with this phase's changes.
  hips / chest / hand_L / hand_R
                   {"offset": [dx, dy, dz]} (from the pose), {"at": [x, y, z]} (root space),
                   {"socket": anchor} (the fist on an anchor point), {"along": (axis, t)} (the fist
                   at t of an anchor axis, 0 its start "a", 1 its end "b")
  look             an anchor name or a point (root space): the head turns to it
  orient           {"hand_R": {"ref": "blade" | "palm" | "fist", "dir": axis | vector}}; "-axis"
                   flips an axis' direction
  chest_turn_deg   the trunk turns about the vertical (+ toward the fighter's left); the pelvis
                   takes 45 % of it, the shoulders and arms all of it
  snap             1..2: the hands and chest arrive this many times faster at their peak than an
                   even ease (a draw, a throw, a strike) and stop on the frame
  step             {"foot": "L" | "R", "fwd": m, "out": m}: that foot lands fwd ahead (-Y) and
                   out to its side of where it stood; with a pose the whole pose is put so (the
                   root moves), without one only the foot moves
  label, event     the keys' label; an event ({"type": event, "frame"}) on this frame
A foot that has to move between two phases steps (an arc, off the ground from lift to
landing, contacts updated); the hips first go over the standing foot. Both moving: the
step's foot (or the one that moves more) goes first. Every frame a leg would lock straight
the body sinks until it reaches; a hand past the arm's reach comes back into it.
Anchors (api resolves them from the scene): {name: {"p": [x, y, z]} | {"a", "b", "dir"},
"rel": "hips" | "world"}, root space, 0.9 m leg; "hips" ones ride the pelvis (its place and
turn) - a scabbard, a pouch.
The doc ends exactly on the last phase's pose (in_place: minus the root, which goes to
doc["root"] per key and doc["root_end"]).
"""
import copy
import math
import os

import numpy as np

from . import animjson as aj
from . import stance
from .strikes import Track, _rz, _quat

POINTS = ("hips", "chest", "hand_L", "hand_R", "foot_L", "foot_R")
POLES = ("leg_L", "leg_R", "arm_L", "arm_R")
UPPER = ("chest", "hand_L", "hand_R")
HEAD_OFF = np.array([0.0, -0.062, 0.255])
SH_DEF = {"L": np.array([0.17, 0.0, 0.17]), "R": np.array([-0.17, 0.0, 0.17])}
HIP_HALF = 0.11
LEG_MAX = 0.9 * 0.965                   # hip joint to the foot point at most (0.9 m leg): the
                                        # importer reads the foot point as the ankle, so this keeps
                                        # the knee bent ~16 deg
STAND_CROUCH = 0.025                    # a standing pose ("stand": true) sits this much lower
LIFT = 0.055
PELVIS_SHARE = 0.45
LIB = os.path.join(os.path.dirname(os.path.dirname(__file__)), "examples", "poses_legionary.json")


def _smooth(t):
    t = min(1.0, max(0.0, float(t)))
    return t * t * (3.0 - 2.0 * t)


def _u(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def snap_m(snap):
    """Arrival slope m of h(u) = 3u^2 - 2u^3 + m (u^3 - u^2) whose peak slope is 1.5 * snap."""
    s = min(2.0, max(1.0, float(snap)))
    us = np.linspace(0, 1, 401)

    def peak(m):
        return float(np.max(6 * us - 6 * us ** 2 + m * (3 * us ** 2 - 2 * us)))
    lo, hi = 0.0, 3.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if peak(mid) < 1.5 * s:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def resolve_pose(spec, lib, fps=30, scale=1.0):
    """A phase's pose -> (p, pole) dicts of numpy vectors, root space or world (0.9 m leg)."""
    if isinstance(spec, str):
        if spec not in lib["poses"]:
            raise ValueError(f"no pose {spec!r} in the library ({sorted(lib['poses'])})")
        pz = lib["poses"][spec]
        if pz.get("stand"):
            k = stance.plant(pz, 0.9, crouch=STAND_CROUCH)
        else:
            k = stance.make_idle(pz, 1, 1, fps, seed=0, leg_length=0.9)["keys"][0]
        sc = 1.0
    elif isinstance(spec, dict) and "doc" in spec:
        d = spec["doc"]
        f = int(spec.get("frame", d["frame_range"][0]))
        k = min(d["keys"], key=lambda x: abs(int(x["frame"]) - f))
        sc = 1.0 / scale
    elif isinstance(spec, dict) and "p" in spec:
        k = spec
        sc = (1.0 / scale) if spec.get("space") == "rig" else 1.0
    else:
        raise ValueError(f"pose: a library name, a pose dict or {{'doc', 'frame'}}, not {spec!r}")
    p = {n: np.asarray(v, float) * sc for n, v in k["p"].items() if n in POINTS}
    pole = {n: np.asarray(v, float) * sc for n, v in (k.get("pole") or {}).items() if n in POLES}
    missing = [n for n in POINTS if n not in p]
    if missing:
        raise ValueError(f"pose has no {missing}")
    return p, pole


def _rot_about(v, c, deg):
    return c + _rz(deg) @ (np.asarray(v, float) - c)


class _Anchors:
    def __init__(self, anchors):
        self.a = anchors or {}

    def _xf(self, v, rel, hips, yaw):
        v = np.asarray(v, float)
        return hips + _rz(yaw) @ v if rel == "hips" else v

    def point(self, name, hips, yaw):
        if isinstance(name, (list, tuple, np.ndarray)):
            return np.asarray(name, float)
        a = self.a.get(name)
        if a is None:
            raise ValueError(f"no anchor {name!r} (anchors: {sorted(self.a)})")
        if "p" in a:
            return self._xf(a["p"], a.get("rel", "world"), hips, yaw)
        return self._xf(a["a"], a.get("rel", "world"), hips, yaw)

    def along(self, name, t, hips, yaw):
        a = self.a.get(name)
        if a is None or "a" not in a:
            raise ValueError(f"{name!r} is not an anchor axis ({{'a', 'b'}})")
        A = self._xf(a["a"], a.get("rel", "world"), hips, yaw)
        B = self._xf(a["b"], a.get("rel", "world"), hips, yaw)
        return A + float(t) * (B - A)

    def direction(self, spec, yaw):
        if not isinstance(spec, str):
            return _u(spec)
        sg = -1.0 if spec.startswith("-") else 1.0
        a = self.a.get(spec.lstrip("-"))
        if a is None:
            raise ValueError(f"no anchor {spec!r}")
        d = a.get("dir")
        if d is None:
            d = np.asarray(a["b"], float) - np.asarray(a["a"], float)
        d = np.asarray(d, float)
        if a.get("rel") == "hips":
            d = _rz(yaw) @ d
        return sg * _u(d)


def make(phases, fps=30, library=None, leg_length=0.9, in_place=True, name="composed",
         anchors=None, shoulder=None, arm_length=None, fist_off=0.07):
    """The clip as an anim doc (world = root space, facing -Y, scaled to leg_length), see the
    module text. shoulder: {"L", "R"} the shoulder joints from the chest point and arm_length
    (shoulder to wrist) in 0.9 m leg units (api._arm_fit); fist_off: wrist to the fist's bar."""
    if not phases:
        raise ValueError("no phases")
    lib = library if isinstance(library, dict) else aj.load(library or LIB)
    scale = leg_length / 0.9 if leg_length else 1.0
    AN = _Anchors(anchors)
    SH = {s: np.asarray((shoulder or SH_DEF)[s], float) for s in "LR"}
    reach_arm = 0.97 * float(arm_length) if arm_length else 0.56
    ph = sorted(phases, key=lambda x: int(x["frame"]))
    frames = [int(x["frame"]) for x in ph]
    if len(set(frames)) != len(frames):
        raise ValueError(f"two phases on one frame: {frames}")
    # ---- the targets of every phase (world, 0.9 m leg)
    T = []
    prev = None
    for i, x in enumerate(ph):
        t = {"frame": int(x["frame"]), "label": x.get("label"), "snap": float(x.get("snap", 1.0))}
        root = np.zeros(3) if prev is None else prev["root"].copy()
        if x.get("pose") is not None:
            p, pole = resolve_pose(x["pose"], lib, fps, scale)
            stp = x.get("step")
            if stp and prev is not None:
                s = stp["foot"]
                d = np.array([float(stp.get("out", 0.0)) * (1 if s == "L" else -1), -float(stp.get("fwd", 0.0)), 0.0])
                want = prev["p"]["foot_" + s] + d
                root = np.array([want[0] - p["foot_" + s][0], want[1] - p["foot_" + s][1], 0.0])
            elif prev is not None:
                root = prev["root"].copy()
            P = {n: v + root for n, v in p.items()}
            PL = {n: v + root for n, v in pole.items()}
            turn = float(x.get("chest_turn_deg", 0.0))
        else:
            if prev is None:
                raise ValueError("the first phase needs a pose")
            P = {n: v.copy() for n, v in prev["p0"].items()}
            PL = {n: v.copy() for n, v in prev["pole0"].items()}
            for s in "LR":
                P["foot_" + s] = prev["p"]["foot_" + s].copy()
            stp = x.get("step")
            if stp:
                s = stp["foot"]
                d = np.array([float(stp.get("out", 0.0)) * (1 if s == "L" else -1), -float(stp.get("fwd", 0.0)), 0.0])
                P["foot_" + s] = P["foot_" + s] + d
                PL["leg_" + s] = PL["leg_" + s] + 0.5 * d     # the knee goes with the leg
            turn = float(x.get("chest_turn_deg", prev["turn"]))
        t["p0"] = {n: v.copy() for n, v in P.items()}
        t["pole0"] = {n: v.copy() for n, v in PL.items()}
        # the trunk turn: shoulders and arms all of it, the pelvis its share
        hy = PELVIS_SHARE * turn
        c = P["hips"]
        for n in UPPER:
            P[n] = _rot_about(P[n], c, turn)
        for s in "LR":
            PL["arm_" + s] = _rot_about(PL["arm_" + s], c, turn)
            PL["leg_" + s] = _rot_about(PL["leg_" + s], c, hy) if hy else PL["leg_" + s]
        # point changes
        for n in ("hips", "chest", "hand_L", "hand_R"):
            ch = x.get(n)
            if not ch:
                continue
            if "offset" in ch:
                P[n] = P[n] + np.asarray(ch["offset"], float)
            if "at" in ch:
                P[n] = np.asarray(ch["at"], float) + root
            if n.startswith("hand") and ("socket" in ch or "along" in ch):
                tgt = (AN.point(ch["socket"], P["hips"], hy) if "socket" in ch
                       else AN.along(ch["along"][0], ch["along"][1], P["hips"], hy))
                sh = P["chest"] + _rz(turn) @ SH[n[-1]]
                P[n] = tgt - fist_off * _u(tgt - sh)
                t.setdefault("pinned", []).append(n)
        # the head's look and the hands' turn
        look = x.get("look")
        if look is not None:
            t["look"] = AN.point(look, P["hips"], hy) if isinstance(look, str) else np.asarray(look, float) + root
        t["orient"] = {}
        for role, o in (x.get("orient") or {}).items():
            t["orient"][role] = (o.get("ref", "fist"), AN.direction(o["dir"], hy), o.get("up"))
        t.update(p=P, pole=PL, root=root, turn=turn, step=(x.get("step") or {}).get("foot"),
                 event=x.get("event"))
        T.append(t)
        prev = t
    f0, f1 = frames[0], frames[-1]
    # ---- tracks: upper body with snap, hips plain; pole offsets from their limbs
    def mid_leg(P, s, yaw):
        hj = P["hips"] + _rz(yaw) @ np.array([HIP_HALF if s == "L" else -HIP_HALF, 0.0, 0.0])
        return 0.5 * (hj + P["foot_" + s])
    tr = {n: Track(fps) for n in ("hips",) + UPPER}
    trp = {n: Track(fps) for n in POLES}
    tturn = Track(fps)
    troot = Track(fps)
    for i, t in enumerate(T):
        for n, tk in tr.items():
            vin = 0.0
            if i > 0 and n != "hips" and t["snap"] > 1.0:
                Ts = (t["frame"] - T[i - 1]["frame"]) / float(fps)
                vin = snap_m(t["snap"]) * (t["p"][n] - T[i - 1]["p"][n]) / Ts
            tk.at(t["frame"], t["p"][n], vin, 0.0)
        hy = PELVIS_SHARE * t["turn"]
        for s in "LR":
            trp["leg_" + s].at(t["frame"], t["pole"]["leg_" + s] - mid_leg(t["p"], s, hy))
            trp["arm_" + s].at(t["frame"], t["pole"]["arm_" + s] - t["p"]["chest"])
        tturn.at(t["frame"], t["turn"])
        troot.at(t["frame"], t["root"])
    # ---- steps: windows (frames) where a foot is off the ground
    steps = []      # (side, fa, fb, A, B)
    for i in range(1, len(T)):
        a, b = T[i - 1], T[i]
        L = b["frame"] - a["frame"]
        mv = {s: b["p"]["foot_" + s] - a["p"]["foot_" + s] for s in "LR"}
        moving = [s for s in "LR" if np.linalg.norm(mv[s]) > 0.005]
        if not moving:
            continue
        if len(moving) == 2:
            lead = b["step"] if b["step"] in moving else max(moving, key=lambda s: np.linalg.norm(mv[s]))
            order = [(lead, 0.20, 0.55), ("R" if lead == "L" else "L", 0.60, 0.92)]
        else:
            order = [(moving[0], 0.25, 0.85)]
        for s, ua, ub in order:
            steps.append((s, a["frame"] + ua * L, a["frame"] + ub * L,
                          a["p"]["foot_" + s], b["p"]["foot_" + s], a["frame"], b["frame"]))

    def feet_at(f):
        P = {}
        lifted = {"L": False, "R": False}
        shift = np.zeros(3)
        for s in "LR":
            # where it stands: the last landing before f (or the first phase)
            pos = T[0]["p"]["foot_" + s].copy()
            for (s2, fa, fb, A, B, ga, gb) in steps:
                if s2 != s:
                    continue
                if f >= fb:
                    pos = B.copy()
                elif f > fa:
                    w = _smooth((f - fa) / (fb - fa))
                    pos = A + (B - A) * w
                    pos[2] += LIFT * math.sin(math.pi * (f - fa) / (fb - fa))
                    lifted[s] = True
                elif f > ga:
                    pos = A.copy()
            P["foot_" + s] = pos
        # the hips go over the standing foot before the other lifts, and come back after it lands
        for (s, fa, fb, A, B, ga, gb) in steps:
            o = "R" if s == "L" else "L"
            st = _stand_of(o, fa)
            d = st - A
            d[2] = 0.0
            if np.linalg.norm(d) < 1e-6:
                continue
            d = _u(d) * 0.024
            pre = (fa - ga) * 0.8
            rise = _smooth((f - (fa - pre)) / max(1e-6, pre))
            fall = 1.0 - _smooth((f - fb) / max(1e-6, (gb - fb)))
            if fa - pre <= f <= gb:
                shift = shift + d * rise * fall
        return P, lifted, shift

    def _stand_of(o, fa):
        """Where foot o stands while the other lifts at fa."""
        pos = T[0]["p"]["foot_" + o].copy()
        for (s2, _fa, fb2, _A, B, _ga, _gb) in steps:
            if s2 == o and fb2 <= fa:
                pos = B.copy()
        return pos

    # the first and the last phase keep their pose exactly; everything between sinks if it must
    n0 = _leg_need(T[0]["p"], PELVIS_SHARE * T[0]["turn"])
    n1 = _leg_need(T[-1]["p"], PELVIS_SHARE * T[-1]["turn"])

    def tneed(f):
        u = (f - T[0]["frame"]) / max(1.0, float(T[-1]["frame"] - T[0]["frame"]))
        return n0 + (n1 - n0) * min(1.0, max(0.0, u))
    # ---- every frame
    on = {"L": [], "R": []}
    keys, roots = [], []
    weights_l = [(t["frame"], 1.0 if t.get("look") is not None else 0.0) for t in T]
    report = {"leg_drop_max_m": 0.0, "arm_pulled": {}}
    for f in range(f0, f1 + 1):
        P = {n: tk(f) for n, tk in tr.items()}
        feet, lifted, shift = feet_at(f)
        P.update(feet)
        turn = float(tturn(f))
        hy = PELVIS_SHARE * turn
        P["hips"] = P["hips"] + shift
        P["chest"] = P["chest"] + 0.6 * shift
        for s in "LR":
            P["hand_" + s] = P["hand_" + s] + 0.6 * shift
            if not lifted[s]:
                on[s].append(f)
        # a leg never locks straight: past what the phases themselves ask the body sinks
        drop = max(0.0, _leg_need(P, hy) - float(tneed(f)))
        if drop > 0:
            for n in ("hips",) + UPPER:
                P[n] = P[n] - np.array([0.0, 0.0, drop])
            report["leg_drop_max_m"] = max(report["leg_drop_max_m"], round(drop * scale, 4))
        # a hand stays in the arm's reach (the elbow never snaps straight)
        for s in "LR":
            sh = P["chest"] + _rz(turn) @ SH[s]
            v = P["hand_" + s] - sh
            r = float(np.linalg.norm(v))
            if r > reach_arm:
                P["hand_" + s] = sh + v * (reach_arm / r)
                report["arm_pulled"][s] = max(report["arm_pulled"].get(s, 0.0), round((r - reach_arm) * scale, 4))
        pole = {}
        for s in "LR":
            pole["leg_" + s] = mid_leg(P, s, hy) + trp["leg_" + s](f)
            pole["arm_" + s] = P["chest"] + trp["arm_" + s](f)
        rt = troot(f)
        root = np.array([rt[0], rt[1], 0.0])
        # the look and the hands' turns: weights ease between phases
        orient = {}
        lw = _wtrack(weights_l, f)
        if lw > 0.001:
            tgt = _last(T, f, lambda t: t.get("look"))
            head = P["chest"] + _rz(turn) @ HEAD_OFF
            orient["head"] = {"fwd": [round(float(c), 4) for c in _u(tgt - head)], "w": round(lw, 3)}
        roles = {r for t in T for r in t["orient"]}
        for r in sorted(roles):
            w = _wtrack([(t["frame"], 1.0 if r in t["orient"] else 0.0) for t in T], f)
            if w > 0.001:
                ref, d, up = _last(T, f, lambda t: t["orient"].get(r))
                o = {"fwd": [round(float(c), 4) for c in d], "ref": ref, "w": round(w, 3)}
                if up is not None:
                    o["up"] = [float(c) for c in up]
                orient[r] = o
        if in_place:
            P = {n: v - root for n, v in P.items()}
            pole = {n: v - root for n, v in pole.items()}
        roots.append([round(float(root[0]) * scale, 4), round(float(root[1]) * scale, 4), 0.0])
        lab = next((t["label"] for t in T if t["frame"] >= f and t["label"]), None) or "compose"
        k = {"frame": f, "interp": "linear", "label": lab,
             "p": {n: [round(float(c), 5) for c in v] for n, v in P.items()},
             "pole": {n: [round(float(c), 5) for c in v] for n, v in pole.items()}}
        if any(abs(t["turn"]) > 1e-6 for t in T):
            k["q"] = {"hips": [round(float(c), 6) for c in _quat(_rz(hy))]}
        if orient:
            k["orient"] = orient
        keys.append(k)
    # ---- the doc (scaled to the rig like defense.make)
    d = aj.new_doc(fps=fps, frame_range=(f0, f1), leg_length=leg_length or 0.9, name=name)
    out = []
    for k in keys:
        w = aj.pose_to_world(k, (0, 0, 0), 0.0, scale)
        k2 = {"frame": k["frame"], "interp": "linear", "label": k["label"], **w}
        for fld in ("q", "orient"):
            if fld in k:
                k2[fld] = k[fld]
        out.append(k2)
    d["keys"] = out
    if any("q" in k for k in keys):
        d["q_space"] = "rest"
    d["loop"] = False
    d["contacts"] = {"foot_" + s: _ranges(on[s]) for s in "LR"}
    d["rig"]["hip_drop"] = 0.0
    d["spine_rest"] = {"chest": [0.0, -0.012, 0.33], "head": [0.0, -0.062, 0.255], "lift": 1.0}
    d["events"] = [{"type": t["event"], "frame": t["frame"]} for t in T if t.get("event")]
    moved = any(np.linalg.norm(t["root"]) > 1e-6 for t in T)
    if in_place and moved:
        d["root"] = roots
        d["root_end"] = roots[-1]
    elif moved:
        d["root_end"] = roots[-1]
    d["compose"] = {"phases": [t["frame"] for t in T],
                    "steps": [{"foot": s, "off": round(fa, 2), "on": round(fb, 2)} for (s, fa, fb, *_r) in steps],
                    "pinned": {str(t["frame"]): t["pinned"] for t in T if t.get("pinned")},
                    "snap": {str(t["frame"]): t["snap"] for t in T if t["snap"] > 1.0},
                    **report}
    d["note"] = (f"composed clip, {len(T)} phases, frames {f0}..{f1}"
                 + (f", {len(steps)} step(s)" if steps else "")
                 + ("; root motion in doc['root']" if d.get("root") else ""))
    return d


def _leg_need(P, hy):
    """How far (m) the hips are above where both legs keep their bend (LEG_MAX)."""
    need = 0.0
    for s in "LR":
        hj = P["hips"] + _rz(hy) @ np.array([HIP_HALF if s == "L" else -HIP_HALF, 0.0, 0.0])
        v = hj - P["foot_" + s]
        h2 = LEG_MAX ** 2 - v[0] ** 2 - v[1] ** 2
        if h2 > 0:
            need = max(need, v[2] - math.sqrt(h2))
        else:
            need = max(need, v[2] + 0.05)
    return max(0.0, need)


def _wtrack(pts, f):
    """Weight eased between phase frames (0/1 at each)."""
    if f <= pts[0][0]:
        return pts[0][1]
    for (fa, a), (fb, b) in zip(pts, pts[1:]):
        if fa <= f <= fb:
            return a + (b - a) * _smooth((f - fa) / float(fb - fa))
    return pts[-1][1]


def _last(T, f, get):
    """The value of the phase being reached at f if it has one, else of the last one before
    that has one, else of the first that has one."""
    nxt = next((t for t in T if t["frame"] >= f), T[-1])
    if get(nxt) is not None:
        return get(nxt)
    before = [get(t) for t in T if t["frame"] < f and get(t) is not None]
    if before:
        return before[-1]
    return next((get(t) for t in T if get(t) is not None), None)


def _ranges(frames):
    out = []
    for f in frames:
        if out and f == out[-1][1] + 1:
            out[-1][1] = f
        else:
            out.append([f, f])
    return out
