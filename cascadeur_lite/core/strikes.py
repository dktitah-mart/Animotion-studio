"""Strike templates built by phases (0.15).

A strike is not a hand gliding to the target. It is:

  guard -> anticipation (chamber back, torso coils, weight back)
        -> acceleration from the ground up (pelvis, then chest, then shoulder, then hand,
           each a frame or two later than the link below it)
        -> lunge (front foot steps, weight drops onto it)
        -> contact (hand at full reach from the shoulder, peak speed on the contact frame)
        -> follow-through (damped) -> recovery.

make_strike() writes that as a cascadeur-lite/anim doc with one key per frame (interp
"linear"), so the easing is the generator's own: every channel is a cubic Hermite curve
between phase waypoints with set velocities (0 = ease in/out, the contact velocity on the
contact frame). Root space: origin on the ground under the guard hips, facing -Y, right
side -X. Rotations of hips and chest are written as "q_space": "rest" (a world turn of the
bone from its rest pose), so they work on any rig.

kinds: "thrust" (gladius thrust from the shoulder, lunge), "cut" (diagonal cut from over
the right shoulder) and "shield_bash" (drive with the left arm and the whole body).
Pure numpy: no Blender needed.
"""
import math

import numpy as np

from . import animjson as aj

KINDS = ("thrust", "cut", "shield_bash", "shield_backhand")

# rest offsets of the shoulders from the chest point for a 0.9 m leg (overridden by the
# rig measurement when the add-on calls this)
SHOULDER_OFFSET = {"R": (-0.17, 0.02, 0.17), "L": (0.17, 0.02, 0.17)}
ARM_LENGTH = 0.56          # shoulder to wrist, 0.9 m leg


# ------------------------------------------------------------------ math helpers

def _rz(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _rx(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _quat(M):
    """3x3 rotation -> [w, x, y, z]."""
    t = np.trace(M)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (M[2, 1] - M[1, 2]) / s, (M[0, 2] - M[2, 0]) / s, (M[1, 0] - M[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(M)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1.0 + M[i, i] - M[j, j] - M[k, k]) * 2
        q = [0.0] * 4
        q[0] = (M[k, j] - M[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (M[j, i] + M[i, j]) / s
        q[1 + k] = (M[k, i] + M[i, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q)


class Track:
    """One channel: waypoints (frame, value, v_in, v_out), velocities in units per second.
    Between waypoints a cubic Hermite; before the first and after the last it holds."""

    def __init__(self, fps):
        self.fps = float(fps)
        self.w = []

    def at(self, frame, value, v_in=0.0, v_out=None):
        value = np.asarray(value, float)
        v_in = np.broadcast_to(np.asarray(v_in, float), value.shape).copy()
        v_out = v_in if v_out is None else np.broadcast_to(np.asarray(v_out, float), value.shape).copy()
        self.w.append((float(frame), value, v_in, v_out))
        self.w.sort(key=lambda x: x[0])
        return self

    def __call__(self, f):
        w = self.w
        if f <= w[0][0]:
            return w[0][1].copy()
        if f >= w[-1][0]:
            return w[-1][1].copy()
        for (fa, pa, _, va), (fb, pb, vb, _) in zip(w, w[1:]):
            if fa <= f <= fb:
                T = fb - fa
                t = (f - fa) / T
                h00 = 2 * t ** 3 - 3 * t ** 2 + 1
                h10 = t ** 3 - 2 * t ** 2 + t
                h01 = -2 * t ** 3 + 3 * t ** 2
                h11 = t ** 3 - t ** 2
                Ts = T / self.fps
                return h00 * pa + h10 * Ts * va + h01 * pb + h11 * Ts * vb
        return w[-1][1].copy()


def _ease_v(D, T_frames, fps, k=1.5):
    """Arrival speed of an ease-in over D metres in T frames (k=2: constant acceleration,
    k=1.5: still the fastest at the end, a little softer)."""
    return k * D / (T_frames / float(fps))


# ------------------------------------------------------------------ the generator

def make_strike(kind="thrust", fps=30, start=1, leg_length=0.9, side=None,
                arm_length=None, shoulder_offset=None, target=None, lunge=None,
                speed=1.0, anticipation=None, follow=None, recover=None, hold_end=6,
                name=None, live=None, step="strike"):
    """Return a cascadeur-lite/anim doc for one strike.
    leg_length: scales the whole template (it is written for 0.9 m and scaled by
    animjson.scale_doc). arm_length / shoulder_offset: the rig's own, in the same
    0.9 m space (the add-on measures them), so the contact pose reaches exactly from the
    shoulder. target: root-space point the strike aims at (default: chest height straight
    ahead for a thrust, head/collar height for a cut, chest for the bash).
    lunge: metres the front foot steps. speed: < 1 slows every phase, > 1 speeds it up.
    anticipation / follow / recover: frame counts of those phases.
    step: "strike" (0.15, the front foot lands with the hit) or "windup" (0.31: the front
    foot steps in while the weapon is drawn back and is planted before the strike fires;
    the chamber is 40% longer unless anticipation is given)."""
    if step not in ("strike", "windup"):
        raise ValueError('step must be "strike" or "windup"')
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    spec = _SPEC[kind]
    side = spec["side"]                         # templates are for a right-handed fighter
    front = spec.get("front", "L")             # gladius R, shield L, left foot forward
    o = 1.0
    al = float(arm_length or ARM_LENGTH)
    soff = {s: np.array(v, float) for s, v in (shoulder_offset or SHOULDER_OFFSET).items()}
    sp = 1.0 / max(0.25, float(speed))
    n_ant = int(round((anticipation or spec["anticipation"] * (1.4 if step == "windup" else 1.0)) * sp))
    n_str = int(round(spec["strike"] * sp))
    n_fol = int(round((follow or spec["follow"]) * sp))
    n_rec = int(round((recover or spec["recover"]) * sp))
    lag = spec["lag"]
    lunge = spec["lunge"] if lunge is None else float(lunge)
    from . import live as _live
    LV = _live.parse(live)                      # 0.28: trunk = coil/lean, arms = wind-up/follow

    g = spec["guard"]
    f_g = start + 3                             # guard held a moment (it breathes in the hold)
    A = f_g + n_ant                             # end of the chamber
    ts = A - 1                                  # pelvis starts forward a frame early (stretch)
    C = ts + lag * 2 + n_str                    # contact
    F = C + n_fol
    R = F + n_rec
    end = R + hold_end

    def M(v):
        v = np.array(v, float)
        v[0] *= o
        return v

    # ---- body tracks
    hips = Track(fps); yaw_h = Track(fps); yaw_c = Track(fps); lean = Track(fps)
    pro = Track(fps); footF = Track(fps); footB = Track(fps)
    a = spec["anticip"]; c = spec["contact"]; fo = spec["follow_pose"]; r = spec["recover_pose"]
    hips_c = M(c["hips"]) + np.array([0, -lunge * 0.72, 0])
    hips_f = hips_c + M(fo["hips_d"])
    hips_r = M(r["hips"]) + np.array([0, -lunge, 0]) * r.get("stay", 0.85)
    hips.at(start, M(g["hips"])).at(f_g, M(g["hips"]) + [0, 0, -0.005])
    # 0.31: with the step on the wind-up the pelvis has travelled most of the lunge by the
    # end of the chamber and only drives the rest into the hit
    st_off = np.array([0, -lunge * 0.6, 0]) if step == "windup" else np.zeros(3)
    hips.at(A, M(a["hips"]) + st_off)
    # pelvis: the first link; it reaches the contact pose 2 lag-steps early and is still
    # moving forward (it decelerates while the arm fires)
    dv = hips_c - (M(a["hips"]) + st_off)
    hips.at(C - lag, hips_c, v_in=dv / (n_str / fps) * 0.6)
    hips.at(F, hips_f).at(R, hips_r).at(end, hips_r)

    for tr, key, k_lag in ((yaw_h, "yaw_h", 1), (yaw_c, "yaw_c", 0), (lean, "lean", 0)):
        tr.at(start, g[key] * o if "yaw" in key else g[key]).at(f_g, g[key] * o if "yaw" in key else g[key])
        g0 = g[key] * o if "yaw" in key else g[key]
        val = (lambda d: g0 + ((d[key] * o if "yaw" in key else d[key]) - g0) * LV["trunk"])
        tr.at(A, val(a))
        d = val(c) - val(a)
        tr.at(C - k_lag * lag, val(c), v_in=d / (n_str / fps) * 0.9, v_out=d / (n_str / fps) * 0.25)
        tr.at(F, val(fo)).at(R, val(r)).at(end, val(r))

    pro.at(start, 0.0).at(A, a["protract"]).at(ts + lag, a["protract"])
    pro.at(C, c["protract"], v_in=1.5 * (c["protract"] - a["protract"]) / ((C - ts - lag) / fps),
           v_out=0.0).at(F, fo["protract"])
    pro.at(R, 0.0).at(end, 0.0)

    # front foot (left for a right-hand strike): lifts as the pelvis starts, lands a frame
    # before contact so the weight lands into the hit
    ff0 = M(g["foot_front"]); ffl = ff0 + np.array([0, -lunge, 0])
    lift, land = (f_g + 1, A - 1) if step == "windup" else (ts + 1, C - 1)
    footF.at(start, ff0).at(lift, ff0)
    mid = (ff0 + ffl) / 2 + np.array([0, 0, 0.07 if lunge > 0.05 else 0.0])
    footF.at((lift + land) / 2.0, mid, v_in=(ffl - ff0) / ((land - lift) / fps) * 1.3)
    footF.at(land, ffl).at(end, ffl)
    fb0 = M(g["foot_back"])
    footB.at(start, fb0).at(end, fb0)
    if r.get("drag", 0) > 0:                   # rear foot follows a little on the recovery
        fbr = fb0 + np.array([0, -lunge * r["drag"], 0])
        footB.at(F + 2, fb0).at(R, fbr).at(end, fbr)

    # ---- the striking hand: its own track, arriving on the contact frame at peak speed
    def chest_at(f):
        h = hips(f)
        return h + _rz(yaw_h(f) * 0.5) @ _rx(lean(f) * 0.6) @ np.array([0, -0.02, 0.37])

    def Rc(f):
        return _rz(yaw_c(f)) @ _rx(lean(f))

    def shoulder_at(f, s):
        fwd = Rc(f) @ np.array([0, -1.0, 0])
        k = 1.0 if s == side else -0.4          # the other shoulder goes back a little
        return chest_at(f) + Rc(f) @ soff[s] + fwd * pro(f) * k

    if target is None:
        target = M(spec["target"])
        target = target + np.array([0, -lunge, 0])
    target = np.asarray(target, float)
    sh_c = shoulder_at(C, side)
    aim = target - sh_c
    aim /= np.linalg.norm(aim)
    hand_c = sh_c + aim * al * spec["reach"]
    # the hand is carried by the shoulder and the turning chest (the proximal links) and
    # the arm extends on top of that (the distal link), so the speeds add up and peak on
    # the contact frame. The arm vector lives in the chest frame: hand = shoulder + Rc @ v.
    def loc(f, world_hand):
        return Rc(f).T @ (np.asarray(world_hand, float) - shoulder_at(f, side))

    arc = spec.get("path", "line") == "arc"
    dirT, lenT, vecT = Track(fps), Track(fps), Track(fps)

    def put(f, v_local, vin=0.0, vout=None):
        if arc:
            n = float(np.linalg.norm(v_local))
            dv_ = np.asarray(vin, float)
            dirT.at(f, v_local / n, v_in=dv_ / max(n, 1e-6) if dv_.ndim else 0.0,
                    v_out=(np.asarray(vout, float) / max(n, 1e-6)) if vout is not None and np.ndim(vout) else None)
            lenT.at(f, n)
        else:
            vecT.at(f, v_local, v_in=vin, v_out=vout)

    gl = loc(f_g, M(g["hand_strike"]))
    put(start, loc(start, M(g["hand_strike"])))
    put(f_g, gl)
    chamber = M(g["hand_strike"]) + (M(a["hand_strike"]) - M(g["hand_strike"])) * LV["arms"] + st_off
    ch_l = loc(A, chamber)
    put(A + 1, ch_l)                           # still loading while the pelvis starts
    t0 = max(A + 1 + lag, C - spec.get("ext", 4))
    st_l = ch_l + Rc(A).T @ M(a.get("hand_settle", (0, 0.01, 0)))
    put(t0, st_l)
    c_l = loc(C, hand_c)
    vdir = spec.get("contact_dir")
    vdir = aim if vdir is None else (lambda v: v / np.linalg.norm(v))(M(vdir))
    ext = c_l - st_l
    v_ext = _ease_v(float(np.linalg.norm(ext)), C - t0, fps, spec["ease_k"])
    vin = (ext / np.linalg.norm(ext)) * v_ext
    vout = (Rc(C).T @ vdir) * v_ext * spec["keep_after"]
    put(C, c_l, vin=vin, vout=vout)
    hand_f = hand_c + (vdir * spec["follow_dist"] + M(fo.get("hand_d", (0, 0, 0)))) * LV["arms"]
    put(F, loc(F, hand_f))
    hand_r = M(r["hand_strike"]) + np.array([0, -lunge * r.get("stay", 0.85), 0])
    put(R, loc(R, hand_r))
    put(end, loc(end, hand_r))
    if arc:
        lenT.w = []                            # length: ease in/out, shortest mid-swing
        for f_, v_ in ((start, gl), (f_g, gl), (A + 1, ch_l), (t0, st_l), (C, c_l),
                       (F, loc(F, hand_f)), (R, loc(R, hand_r)), (end, loc(end, hand_r))):
            lenT.at(f_, float(np.linalg.norm(v_)))

    def hS(f):
        if arc:
            dv = dirT(f)
            v = dv / max(np.linalg.norm(dv), 1e-6) * lenT(f)
        else:
            v = vecT(f)
        return shoulder_at(f, side) + Rc(f) @ v

    # ---- the other hand (shield or guard hand): rides the chest with a counter turn
    oh = Track(fps)
    for f_, pose in ((start, g), (f_g, g), (A, a), (C - lag, c), (F, fo), (R, r)):
        oh.at(f_, np.asarray(pose["other_rel"], float))
    E = spec["elbow"]
    elb = Track(fps)
    elb.at(start, E["guard"]).at(f_g, E["guard"]).at(A, E["anticip"]).at(t0, E["anticip"])
    elb.at(C, E["contact"]).at(F, E["contact"]).at(R, E["guard"]).at(end, E["guard"])

    # ---- 0.15: the wrist. Per phase: where the blade (or the fist) points and where the
    # back of the hand faces, so a cut travels edge first and a shield keeps facing the
    # enemy. Entries are (fwd, up or None, frame, edge or None): frame "c" the chest frame
    # at that phase, "w" root space, a number: that fraction of the chest yaw only. With
    # edge, up is worked out so the blade's edge leads along that direction.
    ho = spec.get("hand_orient")
    oF = oU = None
    if ho:
        ref = ho.get("ref", "blade")

        def _u(v):
            v = np.asarray(v, float)
            return v / max(np.linalg.norm(v), 1e-9)

        def _ent(e, f):
            if isinstance(e, str):                   # "swing" / "swing_end": from the motion
                V = _u(vdir)
                B = _u(aim - V * aim.dot(V))
                if e == "swing_end":
                    B = _u(B + V * ho.get("follow_tilt", 1.0))
                edge = V
            else:
                fw, up, fr, edge = (tuple(e) + (None,) * 4)[:4]
                if fr == "aim":                     # along the strike line (fwd: an offset from straight ahead)
                    B = _u(aim + np.asarray(fw, float) - np.array([0, -1.0, 0]))
                    return B, _u(np.asarray(up, float))
                R = Rc(f) if fr == "c" else (np.eye(3) if fr in ("w", None) else _rz(yaw_c(f) * float(fr)))
                B = _u(R @ np.asarray(fw, float))
                if edge is None:
                    return B, _u(R @ np.asarray(up, float))
                edge = R @ np.asarray(edge, float)
            e_ = _u(edge - B * np.dot(edge, B))
            back = np.cross(e_, B) if side == "R" else np.cross(B, e_)
            return B, _u(back)

        oF, oU = Track(fps), Track(fps)
        for f_, ph in ((start, "guard"), (f_g, "guard"), (A, "anticip"), (t0, "anticip"),
                       (C, "contact"), (F, "follow"), (R, "recover"), (end, "recover")):
            Bv, Uv = _ent(ho[ph], f_)
            oF.at(f_, Bv)
            oU.at(f_, Uv)

    keys = []
    other = "hand_L" if side == "R" else "hand_R"
    strike = "hand_" + side
    for f in range(start, end + 1):
        h = hips(f); ch = chest_at(f)
        p = {"hips": h, "chest": ch,
             "foot_" + front: footF(f),
             "foot_" + ("R" if front == "L" else "L"): footB(f),
             strike: hS(f)}
        # the other hand: chest-relative offset turned by part of the chest yaw
        rel = M(oh(f))
        p[other] = ch + _rz(yaw_c(f) * spec["other_follow"]) @ rel
        p["shoulder_R"] = shoulder_at(f, "R")
        p["shoulder_L"] = shoulder_at(f, "L")
        # head: eyes stay on the target (the neck counter-turns the chest yaw)
        p["head"] = ch + _rz(yaw_c(f) * 0.2) @ _rx(lean(f) * 0.4) @ np.array([0, -0.035, 0.26])
        # poles: knees ahead of the feet, elbows down and out
        pole = {}
        for s in "LR":
            hip_s = h + _rz(yaw_h(f)) @ np.array([0.1 if s == "L" else -0.1, 0, 0])
            ft = p["foot_" + s]
            m = (hip_s + ft) / 2
            pole["leg_" + s] = m + np.array([0, -0.32, 0])
            sh = p["shoulder_" + s]
            hd = p["hand_" + s]
            m = (sh + hd) / 2
            lat = 1.0 if s == "L" else -1.0
            pole["arm_" + s] = m + Rc(f) @ np.array([0.22 * lat, 0.08, -0.22])
        # the striking elbow follows its own phase track (behind the body in a chamber, up
        # and out for a cut, down under the arm at contact); the other elbow sits back
        sh, hd = p["shoulder_" + side], p[strike]
        pole["arm_" + side] = (sh + hd) / 2 + Rc(f) @ elb(f)
        so_ = "L" if side == "R" else "R"
        sh, hd = p["shoulder_" + so_], p["hand_" + so_]
        pole["arm_" + so_] = (sh + hd) / 2 + Rc(f) @ np.array(spec["other_elbow"], float)
        q = {"hips": _quat(_rz(yaw_h(f)) @ _rx(lean(f) * 0.25)),
             "chest": _quat(Rc(f))}
        key = {"frame": f, "label": _label(f, f_g, A, C, F, R), "interp": "linear",
               "p": {k: [round(float(x), 5) for x in v] for k, v in p.items()},
               "q": {k: [round(float(x), 6) for x in v] for k, v in q.items()},
               "pole": {k: [round(float(x), 5) for x in v] for k, v in pole.items()}}
        orient = {}
        if oF is not None:
            fw_, up_ = oF(f), oU(f)
            fw_ = fw_ / max(np.linalg.norm(fw_), 1e-9)
            orient[strike] = {"fwd": [round(float(x), 4) for x in fw_],
                              "up": [round(float(x), 4) for x in up_], "ref": ho.get("ref", "blade")}
        # the eyes stay on the target: the head looks at it (the neck limits are the rig's)
        lk = target - p["head"]
        orient["head"] = {"fwd": [round(float(x), 4) for x in lk / np.linalg.norm(lk)],
                          "up": [0.0, 0.0, 1.0]}
        key["orient"] = orient
        keys.append(key)

    d = aj.new_doc(fps=fps, frame_range=(start, end), leg_length=0.9,
                   name=name or f"{kind}_phased")
    d["q_space"] = "rest"
    d["keys"] = keys
    back = "foot_" + ("R" if front == "L" else "L")
    d["contacts"] = {back: [[start, end]], "foot_" + front: [[start, lift - 1], [land, end]]}
    d["events"] = [{"frame": C, "type": "impact", "point": spec["impact_point"],
                    "target": spec["impact_target"], "hitstop": spec["hitstop"],
                    "kind": spec.get("impact_kind", _IMPACT_KIND.get(kind, "thrust"))}]
    d["props"] = {"weapon": {"hand": "R", "mass": 1.0}, "shield": {"hand": "L", "mass": 8.0}}
    d["rig"]["arm_length"] = al
    d["rig"]["hip_drop"] = 0.0              # 0.28: hips point level with the hip joints
    _live.stamp(d, LV)
    # 0.28: the spine keeps the rig's rest curve; only the turn and lean from this template's
    # neutral chest and head offsets go on it (see animio.apply_pose)
    d["spine_rest"] = {"chest": [0.0, -0.02, 0.37], "head": [0.0, -0.035, 0.26]}
    d["phases"] = {"guard": [start, f_g], "anticipation": [f_g, A], "acceleration": [ts, C],
                   "contact": C, "follow_through": [C, F], "recovery": [F, R]}
    fr_, vv = speed_profile(d, spec["impact_point"])
    d["note"] = (f"{kind}: phased template (anticipation {n_ant} fr, strike {C - ts} fr, "
                 f"lunge {lunge:.2f} m, hand peak {vv.max():.1f} m/s at frame {int(fr_[vv.argmax()])}, "
                 f"contact {C})")
    if leg_length and abs(leg_length - 0.9) > 1e-6:
        d = aj.scale_doc(d, leg_length / 0.9)
    return d


def _label(f, f_g, A, C, F, R):
    if f <= f_g:
        return "guard"
    if f <= A:
        return "anticipation"
    if f < C:
        return "acceleration"
    if f == C:
        return "contact"
    if f <= F:
        return "follow_through"
    if f <= R:
        return "recovery"
    return "hold"


def speed_profile(doc, point):
    """Speed (m/s) of a point per frame, from the dense evaluation."""
    dn = aj.evaluate(doc)
    p = dn["p"][point]
    v = np.linalg.norm(np.diff(p, axis=0), axis=1) * float(doc.get("fps", 30))
    return dn["frames"][1:], v


# ------------------------------------------------------------------ the templates
# Values for a 0.9 m leg, right-hand strike, root space (-Y forward, right is -X).
# other_rel: the other hand relative to the chest point (turned by other_follow x chest yaw).

_GUARD = {"hips": (0, 0, 0.86), "yaw_h": 0.0, "yaw_c": 0.0, "lean": 6.0,
          "foot_front": (0.1, -0.3, 0.04), "foot_back": (-0.1, 0.15, 0.04),
          "hand_strike": (-0.18, -0.24, 1.06), "other_rel": (0.13, -0.5, 0.17)}

# 0.30: what the hit is, for the victim (impact.KINDS)
_IMPACT_KIND = {"thrust": "thrust", "cut": "slash", "shield_bash": "bash", "shield_backhand": "bash"}

_SPEC = {
    "thrust": {
        "side": "R", "anticipation": 9, "strike": 7, "follow": 5, "recover": 16, "lag": 1,
        "lunge": 0.42, "reach": 0.97, "ease_k": 2.0, "ext": 4, "keep_after": 0.25,
        "follow_dist": 0.07, "other_follow": 0.4, "hitstop": 2,
        "impact_point": "hand_R", "impact_target": "enemy:belly",
        "target": (-0.05, -1.45, 1.12),
        # elbow pole offsets from the shoulder-hand midpoint, chest frame
        "elbow": {"guard": (-0.12, 0.22, -0.2), "anticip": (-0.05, 0.45, -0.12),
                  "contact": (-0.12, 0.04, -0.3)},
        "other_elbow": (0.22, 0.08, -0.22),
        # the wrist: thumb up in guard and in the chamber, turning palm down into the
        # thrust (the blade lies flat, edges sideways, and the turn adds to the reach)
        "hand_orient": {"ref": "blade",
                        "guard": ((0, -0.75, 0.66), (-1, 0, 0), "c"),
                        "anticip": ((0, -1, 0.12), (-1, 0, 0.2), "c"),
                        "contact": ((0, -1, 0), (0, 0, 1), "aim"),
                        "follow": ((0, -1, -0.05), (0, 0, 1), "aim"),
                        "recover": ((0, -0.75, 0.66), (-1, 0, 0), "c")},
        "guard": _GUARD,
        # chamber: weight back and down, pelvis and chest turned away, hand pulled back
        # past the hip, elbow behind, the shoulder drawn back
        "anticip": {"hips": (0.0, 0.07, 0.82), "yaw_h": -14.0, "yaw_c": -32.0, "lean": 2.0,
                    "protract": -0.05, "hand_strike": (-0.24, 0.1, 1.03),
                    "hand_settle": (0, 0.015, -0.005), "other_rel": (0.05, -0.52, 0.18)},
        "contact": {"hips": (0.0, 0.0, 0.77), "yaw_h": 18.0, "yaw_c": 32.0, "lean": 15.0,
                    "protract": 0.07, "other_rel": (0.2, -0.36, 0.12)},
        "follow_pose": {"hips_d": (0, -0.04, -0.015), "yaw_h": 20.0, "yaw_c": 34.0, "lean": 17.0,
                        "protract": 0.06, "hand_d": (0, 0, -0.03), "other_rel": (0.2, -0.36, 0.12)},
        "recover_pose": {"hips": (0, 0.0, 0.82), "yaw_h": 0.0, "yaw_c": 0.0, "lean": 7.0,   # 0.28: 0.85 locked the back knee once the pelvis sat at the hip joints
                         "hand_strike": (-0.2, -0.22, 1.05), "other_rel": (0.13, -0.5, 0.17),
                         "stay": 0.72, "drag": 0.0},
    },
    "cut": {
        "side": "R", "anticipation": 10, "strike": 6, "follow": 7, "recover": 16, "lag": 1,
        "lunge": 0.3, "reach": 0.93, "ease_k": 2.0, "ext": 5, "keep_after": 0.55,
        "follow_dist": 0.38, "other_follow": 0.45, "hitstop": 2,
        "impact_point": "hand_R", "impact_target": "enemy:chest",
        "target": (0.2, -1.15, 0.95),
        # the blade goes down and across, from over the right shoulder to the left hip
        "contact_dir": (0.55, -0.35, -0.76),
        "path": "arc",
        "elbow": {"guard": (-0.12, 0.22, -0.2), "anticip": (-0.3, 0.12, 0.28),
                  "contact": (-0.12, 0.02, -0.28)},
        "other_elbow": (0.22, 0.08, -0.22),
        # the wrist: the blade cocked back over the right shoulder with the edge to the
        # front, then forward across the swing edge first, then down to the left hip
        "hand_orient": {"ref": "blade", "follow_tilt": 1.3,
                        "guard": ((0, -0.75, 0.66), (-1, 0, 0), "c"),
                        "anticip": ((0.35, 0.65, 0.65), None, "c", (0.1, -0.6, 0.8)),
                        "contact": "swing",
                        "follow": "swing_end",
                        "recover": ((0, -0.75, 0.66), (-1, 0, 0), "c")},
        "guard": _GUARD,
        "anticip": {"hips": (-0.01, 0.06, 0.85), "yaw_h": -16.0, "yaw_c": -38.0, "lean": -4.0,
                    "protract": -0.04, "hand_strike": (-0.28, 0.12, 1.74),
                    "hand_settle": (0, 0.03, 0.02), "other_rel": (0.06, -0.52, 0.12)},
        "contact": {"hips": (0.0, 0.0, 0.8), "yaw_h": 16.0, "yaw_c": 30.0, "lean": 16.0,
                    "protract": 0.05, "other_rel": (0.22, -0.3, 0.08)},
        "follow_pose": {"hips_d": (0.0, -0.05, -0.03), "yaw_h": 22.0, "yaw_c": 40.0, "lean": 22.0,
                        "protract": 0.03, "hand_d": (0, 0.0, -0.05), "other_rel": (0.24, -0.26, 0.06)},
        "recover_pose": {"hips": (0, 0.0, 0.85), "yaw_h": 0.0, "yaw_c": 0.0, "lean": 7.0,
                         "hand_strike": (-0.2, -0.22, 1.05), "other_rel": (0.13, -0.5, 0.17),
                         "stay": 0.8, "drag": 0.0},
    },
    # the bash: the left (shield) arm is the striking limb; the right hand keeps the gladius
    # chambered at the hip, ready to stab after the shield opens the enemy
    "shield_bash": {
        "side": "L", "anticipation": 8, "strike": 6, "follow": 5, "recover": 16, "lag": 1,
        "lunge": 0.38, "reach": 0.82, "ease_k": 2.0, "ext": 4, "keep_after": 0.2,
        "follow_dist": 0.05, "other_follow": 0.6, "hitstop": 3,
        "impact_point": "hand_L", "impact_target": "enemy:shield",
        "target": (0.08, -1.4, 1.25),
        "elbow": {"guard": (0.22, 0.08, -0.22), "anticip": (0.26, 0.12, -0.12),
                  "contact": (0.22, 0.04, -0.25)},
        "other_elbow": (-0.08, 0.32, -0.18),
        # the wrist: a centre-grip shield, the fist across the body and the back of the
        # hand (the shield's face) toward the enemy all through; it turns with only a
        # third of the chest so the face stays on him
        "hand_orient": {"ref": "fist",
                        "guard": ((-1, 0, -0.1), (0, -1, 0), 0.3),
                        "anticip": ((-1, 0.1, -0.1), (0, -1, 0.05), 0.3),
                        "contact": ((-1, 0, -0.05), (0, -1, 0), 0.3),
                        "follow": ((-1, 0, -0.05), (0, -1, 0), 0.3),
                        "recover": ((-1, 0, -0.1), (0, -1, 0), 0.3)},
        "guard": {"hips": (0, 0, 0.86), "yaw_h": 0.0, "yaw_c": 0.0, "lean": 6.0,
                  "foot_front": (0.1, -0.3, 0.04), "foot_back": (-0.1, 0.15, 0.04),
                  "hand_strike": (0.12, -0.52, 1.42), "other_rel": (-0.18, -0.19, -0.18)},
        # coil: shield pulled into the chest, left shoulder turned back, weight back;
        # the right hand keeps the gladius at the hip, ready to stab once the shield opens him
        "anticip": {"hips": (0.0, 0.08, 0.81), "yaw_h": 12.0, "yaw_c": 26.0, "lean": 4.0,
                    "protract": -0.04, "hand_strike": (0.1, -0.26, 1.3),
                    "hand_settle": (0, 0.01, 0), "other_rel": (-0.2, 0.0, -0.2)},
        "contact": {"hips": (0.0, 0.0, 0.78), "yaw_h": -14.0, "yaw_c": -20.0, "lean": 14.0,
                    "protract": 0.08, "other_rel": (-0.2, -0.1, -0.2)},
        "follow_pose": {"hips_d": (0.0, -0.05, -0.01), "yaw_h": -15.0, "yaw_c": -22.0, "lean": 15.0,
                        "protract": 0.07, "hand_d": (0, 0, 0), "other_rel": (-0.2, -0.1, -0.2)},
        "recover_pose": {"hips": (0, 0.0, 0.82), "yaw_h": 0.0, "yaw_c": 0.0, "lean": 7.0,
                         "hand_strike": (0.12, -0.52, 1.42), "other_rel": (-0.18, -0.19, -0.18),
                         "stay": 0.8, "drag": 0.0},
    },
    # 0.30: the shield swung backhand: the shield fist goes across to the right shoulder
    # with the left shoulder turned forward, then the chest unwinds and the arm sweeps
    # out to the left, the shield's face (the back of the fist) leading into the head.
    # It ends with the right shoulder back: loaded for a forehand cut.
    "shield_backhand": {
        "side": "L", "anticipation": 9, "strike": 5, "follow": 6, "recover": 16, "lag": 1,
        "lunge": 0.18, "reach": 0.9, "ease_k": 2.0, "ext": 3, "keep_after": 0.45,
        "follow_dist": 0.3, "other_follow": 0.6, "hitstop": 3,
        "impact_point": "hand_L", "impact_target": "enemy:head", "impact_kind": "bash",
        "target": (0.06, -1.05, 1.42),
        "contact_dir": (0.85, -0.45, -0.05),
        "path": "arc",
        "elbow": {"guard": (0.22, 0.08, -0.22), "anticip": (0.05, -0.25, 0.12),
                  "contact": (0.1, 0.18, -0.25)},
        "other_elbow": (-0.08, 0.32, -0.18),
        # the wrist: fist up across the chest, the back of it (the shield's face) toward
        # the right; at contact it faces where the swing goes (left and forward)
        "hand_orient": {"ref": "fist",
                        "guard": ((-1, 0, -0.1), (0, -1, 0), 0.3),
                        "anticip": ((0.1, -0.35, 1.0), (-0.9, -0.4, 0.0), "c"),
                        "contact": ((0.2, -0.3, 1.0), (0.85, -0.5, 0.0), "w"),
                        "follow": ((0.3, -0.1, 1.0), (0.7, 0.6, 0.0), "w"),
                        "recover": ((-1, 0, -0.1), (0, -1, 0), 0.3)},
        "guard": {"hips": (0, 0, 0.86), "yaw_h": 0.0, "yaw_c": 0.0, "lean": 6.0,
                  "foot_front": (0.1, -0.3, 0.04), "foot_back": (-0.1, 0.15, 0.04),
                  "hand_strike": (0.12, -0.52, 1.42), "other_rel": (-0.18, -0.19, -0.18)},
        "anticip": {"hips": (0.0, 0.05, 0.83), "yaw_h": -14.0, "yaw_c": -34.0, "lean": 5.0,
                    "protract": 0.03, "hand_strike": (-0.32, -0.22, 1.36),
                    "hand_settle": (-0.02, 0.0, 0.01), "other_rel": (-0.2, 0.08, -0.22)},
        "contact": {"hips": (0.0, 0.0, 0.8), "yaw_h": 10.0, "yaw_c": 20.0, "lean": 10.0,
                    "protract": 0.06, "other_rel": (-0.22, 0.12, -0.2)},
        "follow_pose": {"hips_d": (0.0, -0.02, 0.0), "yaw_h": 14.0, "yaw_c": 32.0, "lean": 10.0,
                        "protract": 0.03, "hand_d": (0.05, 0.05, 0.02), "other_rel": (-0.24, 0.14, -0.18)},
        "recover_pose": {"hips": (0, 0.0, 0.84), "yaw_h": 0.0, "yaw_c": 0.0, "lean": 7.0,
                         "hand_strike": (0.12, -0.52, 1.42), "other_rel": (-0.18, -0.19, -0.18),
                         "stay": 0.8, "drag": 0.0},
    },
}
