"""0.17: a relaxed walk cycle and a breathing stance, both seamless loops (no Blender needed).

make_walk(): one gait cycle (two steps) with what makes a walk read as a person and not a
pair of sliding feet:
  - the foot rolls: heel strike with the toes up, flat foot, heel rise and push off the
    ball, the toes lifted again before the next strike;
  - the swing foot travels on a minimum-jerk path, highest early in the swing;
  - the pelvis is highest over the standing foot (mid-stance), lowest in double support,
    sways toward the standing foot, turns with the swinging leg and drops on the swing
    side; the chest turns against it;
  - the arms swing against the legs, more forward than back, the elbow bends as the hand
    comes forward;
  - the head stays level and looks a few metres ahead.
The hips are lowered on any frame where a standing leg would have to over-stretch, so the
knees never lock or pop.

in_place=True (the default) gives the game clip: the body stays over the origin and the
feet slide back at exactly the walk speed (doc["walk"]["speed_mps"]); move the character
at that speed and the feet stay put on the ground. in_place=False walks forward (-Y).
The last key equals the first (in place), so the clip loops without a pop.

make_breath(): a standing stance that breathes. style "ease" (at ease: weight on one leg,
slow deep breaths, arms hanging) or "guard" (combat stance from the pose library: faster
breathing, knees soft). All periods divide the clip length, so it loops.

Root space: origin on the ground, facing -Y, Z up, metres, leg length 0.9 (scale_doc for
another rig). Rotations "q" are written with "q_space": "rest".
"""
import math

import numpy as np

from . import animjson as aj
from .strikes import _rz, _rx, _quat, SHOULDER_OFFSET, ARM_LENGTH

SOLE = 0.04             # point height of a flat foot (library convention)
ANKLE = 0.045           # ankle above the foot point
HEEL = np.array([0.0, 0.07, -SOLE])     # heel contact, foot-local (toes at -Y)
BALL = np.array([0.0, -0.12, -SOLE])    # ball of the foot, foot-local
REACH = 0.965


def _ry(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _mj(s):
    """Minimum-jerk 0..1."""
    s = min(1.0, max(0.0, s))
    return s * s * s * (10 - 15 * s + 6 * s * s)


def _smooth(s):
    s = min(1.0, max(0.0, s))
    return s * s * (3 - 2 * s)


def _interp(table, s):
    """Piecewise smoothstep through [(s, value), ...] (s ascending)."""
    if s <= table[0][0]:
        return table[0][1]
    for (s0, v0), (s1, v1) in zip(table, table[1:]):
        if s <= s1:
            return v0 + (v1 - v0) * _smooth((s - s0) / (s1 - s0))
    return table[-1][1]


def _r3(v):
    return [round(float(x), 5) for x in v]


def _foot_state(u, side_x, toe_out, stride, y_strike, stance=0.62, strike_pitch=16.0,
                push_pitch=36.0, lift=0.055):
    """Foot point and rotation of one foot at gait phase u (0 = its heel strike), in the
    travelling frame. Returns (point, R, on_ground)."""
    Ryaw = _rz(toe_out)
    flat_at = 0.09                 # heel rocker ends
    rise_at = 0.40                 # heel starts to come up
    if u < stance:
        base = np.array([side_x, y_strike, SOLE])
        if u < flat_at:            # heel rocker: toes come down around the heel
            pitch = -strike_pitch * (1 - _smooth(u / flat_at))
            piv = base + Ryaw @ HEEL
        elif u < rise_at:
            pitch, piv = 0.0, None
        else:                      # heel rise: the foot turns over the ball
            pitch = push_pitch * ((u - rise_at) / (stance - rise_at)) ** 1.6
            piv = base + Ryaw @ BALL
        R = Ryaw @ _rx(pitch)
        if piv is None:
            return base, R, True
        p = piv + R @ (-(BALL if pitch > 0 else HEEL))
        return p, R, True
    # swing: from the toe-off state to the next heel strike, a stride ahead
    s = (u - stance) / (1 - stance)
    p0, R0, _ = _foot_state(stance - 1e-6, side_x, toe_out, stride, y_strike, stance,
                            strike_pitch, push_pitch, lift)
    p1, R1, _ = _foot_state(0.0, side_x, toe_out, stride, y_strike - stride, stance,
                            strike_pitch, push_pitch, lift)
    pitch = _interp([(0.0, push_pitch), (0.3, 4.0), (0.7, -6.0), (1.0, -strike_pitch)], s)
    k = _mj(s)
    p = p0 + (p1 - p0) * k
    # the ankle is highest early in the swing (the knee folds), then the foot comes down
    # and skims the ground under the body before reaching for the next strike
    p[2] += lift * (math.exp(-((s - 0.27) / 0.19) ** 2) + 0.25 * math.sin(math.pi * s))
    return p, Ryaw @ _rx(pitch), False


def make_walk(cycle_s=1.1, step_m=0.62, fps=30, in_place=True, arm_length=None,
              shoulder_offset=None, arm_swing=17.0, name="walk_free"):
    """One relaxed gait cycle (left heel strike to the next one), keyed every frame,
    frame N+1 = frame 1. See the module docstring."""
    al = float(arm_length or ARM_LENGTH)
    so = {s: np.asarray((shoulder_offset or SHOULDER_OFFSET)[s], float) for s in "LR"}
    n = int(round(cycle_s * fps))
    T = n / float(fps)
    stride = 2.0 * step_m
    v = stride / T
    feet_x = {"L": 0.085, "R": -0.085}
    toe_out = {"L": 6.0, "R": -6.0}
    strike_ahead = 0.34                     # flat-foot point ahead of the hips at heel strike
    leg = 0.9
    h_mid, h_low = 0.935, 0.905             # pelvis height: mid-stance / double support

    def state(f):
        u = (f - 1) / float(n)              # 0..1 (frame n+1 = 1)
        t = u * T
        hip_y = -v * t
        hips = np.array([0.0, hip_y, 0.0])
        # sway toward the standing foot, highest over it (mid-stance at u .31 / .81)
        hips[0] = 0.021 * math.sin(2 * math.pi * (u - 0.06))
        hips[1] += 0.006 * math.sin(4 * math.pi * (u - 0.06))   # slows at mid-stance
        hips[2] = h_low + (h_mid - h_low) * 0.5 * (1 + math.cos(4 * math.pi * (u - 0.31)))
        feet = {}
        for s, off in (("L", 0.0), ("R", 0.5)):
            uu = (u - off) % 1.0
            # the stride this foot is in started at its last heel strike
            t_strike = (u - uu) * T
            y_strike = -v * t_strike - strike_ahead
            feet[s] = _foot_state(uu, feet_x[s], toe_out[s], stride, y_strike)
        return u, hips, feet

    # pelvis height: never over-stretch a standing leg (soft knee kept)
    raw = [state(f) for f in range(1, n + 1)]
    hz = []
    for u, hips, feet in raw:
        z = hips[2]
        for s, (p, R, on) in feet.items():
            hip = hips + _rz(-5.0 * math.cos(2 * math.pi * u)) @ np.array([0.1 if s == "L" else -0.1, 0, 0])
            ankle = p + R @ np.array([0, 0, ANKLE])
            d = ankle - hip
            horiz = math.hypot(d[0], d[1])
            L = leg * REACH
            if on or p[2] < SOLE + 0.03:
                z = min(z, ankle[2] + math.sqrt(max(L * L - horiz * horiz, 0.0)))
        hz.append(z)
    # smooth the clamp around the loop
    hz = np.array(hz)
    for _ in range(3):
        hz = np.minimum(hz, 0.25 * np.roll(hz, 1) + 0.5 * hz + 0.25 * np.roll(hz, -1))
        hz = 0.25 * np.roll(hz, 1) + 0.5 * hz + 0.25 * np.roll(hz, -1)
    drop_max = float(max(r[1][2] - z for r, z in zip(raw, hz)))

    keys = []
    for i, f in enumerate(list(range(1, n + 1)) + [n + 1]):
        u, hips, feet = state(f) if f <= n else state(1)
        hips = hips.copy()
        hips[2] = hz[i % n]
        if f > n and not in_place:          # the travelling clip goes on one stride
            hips[1] -= stride
            feet = {s: (p - np.array([0, stride, 0]), R, on) for s, (p, R, on) in feet.items()}
        yaw_h = -5.0 * math.cos(2 * math.pi * u)
        roll_h = -3.0 * math.sin(2 * math.pi * (u - 0.06))
        yaw_c = 4.5 * math.cos(2 * math.pi * u)
        Rh = _rz(yaw_h) @ _ry(roll_h) @ _rx(-3.0)
        Rc = _rz(yaw_c) @ _rx(-4.0)
        breath = math.sin(2 * math.pi * 2 * u)
        ch = hips + np.array([-0.35 * hips[0], -0.03, 0.33 + 0.003 * breath])
        sh = {s: ch + Rc @ so[s] for s in "LR"}
        p = {"hips": hips, "chest": ch, "shoulder_L": sh["L"], "shoulder_R": sh["R"]}
        # head: steady, a little ahead of the chest
        p["head"] = ch + _rz(yaw_c * 0.15) @ np.array([0.0, -0.045, 0.26])
        q = {"hips": _quat(Rh), "chest": _quat(Rc)}
        for s, (fp, R, on) in feet.items():
            p["foot_" + s] = fp
            q["foot_" + s] = _quat(R)
        # arms: against the legs (left arm forward when the right heel strikes, u .5)
        pole = {}
        for s, ph in (("L", 0.5), ("R", 0.0)):
            c = math.cos(2 * math.pi * (u - ph - 0.04))    # a beat behind the leg
            phi = 4.0 + arm_swing * c                      # + forward
            fwd = max(phi, 0.0) / (4.0 + arm_swing)
            lat = 0.045 if s == "L" else -0.045
            bend = 0.92 - 0.06 * fwd                       # elbow bends as the hand comes forward
            hand = sh[s] + _rz(yaw_c) @ _rx(-phi) @ np.array([lat, -0.02, -al * bend])
            hand = hand + np.array([0, -0.05 * fwd, 0.03 * fwd])
            p["hand_" + s] = hand
            pole["arm_" + s] = (sh[s] + hand) / 2 + _rz(yaw_c) @ np.array([lat * 3, 0.25, 0.0])
            fp, R, on = feet[s]
            hip = hips + _rz(yaw_h) @ np.array([0.1 if s == "L" else -0.1, 0, 0])
            pole["leg_" + s] = (hip + fp) / 2 + _rz(toe_out[s]) @ np.array([0, -0.35, 0])
        if in_place:
            back = np.array([0.0, -v * u * T, 0.0])
            p = {k: x - back for k, x in p.items()}
            pole = {k: x - back for k, x in pole.items()}
        look = np.array([0.0, -1.0, -0.12])
        keys.append({"frame": f, "interp": "linear", "label": _walk_label(u, f > n),
                     "p": {k: _r3(x) for k, x in p.items()},
                     "q": {k: [round(float(x), 6) for x in v_] for k, v_ in q.items()},
                     "pole": {k: _r3(x) for k, x in pole.items()},
                     "orient": {"head": {"fwd": [round(float(x), 4) for x in look / np.linalg.norm(look)],
                                         "up": [0.0, 0.0, 1.0]}}})
    d = aj.new_doc(fps=fps, frame_range=(1, n + 1), leg_length=0.9, name=name)
    d["q_space"] = "rest"
    d["keys"] = keys
    d["loop"] = True
    d["contacts"] = {"foot_L": _ranges([f for f, k in zip(range(1, n + 2), keys)
                                        if ((f - 1) / n) % 1.0 < 0.62]),
                     "foot_R": _ranges([f for f, k in zip(range(1, n + 2), keys)
                                        if ((f - 1) / n - 0.5) % 1.0 < 0.62])}
    d["walk"] = {"speed_mps": round(v, 4), "cycle_s": round(T, 4), "step_m": step_m,
                 "in_place": bool(in_place), "frames_per_cycle": n, "hips_lowered_max_m": round(drop_max, 4)}
    d["rig"]["arm_length"] = al
    d["note"] = (f"relaxed walk: {v:.2f} m/s, {60 / (T / 2):.0f} steps/min, step {step_m:.2f} m, "
                 f"{'in place (move the character at that speed)' if in_place else 'travelling -Y'}; "
                 f"loops (frame {n + 1} = frame 1)")
    return d


def _walk_label(u, last):
    if last:
        return "loop"
    for at, lab in ((0.0, "L heel strike"), (0.12, "L stance"), (0.31, "L mid-stance"),
                    (0.5, "R heel strike"), (0.62, "L toe off"), (0.81, "R mid-stance")):
        if abs(u - at) < 0.5 / 33:
            return lab
    return "walk"


def _ranges(frames):
    out = []
    for f in frames:
        if out and f == out[-1][1] + 1:
            out[-1][1] = f
        else:
            out.append([f, f])
    return out


def make_breath(style="ease", seconds=8.0, fps=30, pose=None, arm_length=None,
                shoulder_offset=None, intensity=1.0, name=None):
    """A breathing stance that loops. style "ease" builds its own at-ease pose; "guard"
    needs `pose` (a library pose, e.g. poses_legionary.json "guard")."""
    al = float(arm_length or ARM_LENGTH)
    so = {s: np.asarray((shoulder_offset or SHOULDER_OFFSET)[s], float) for s in "LR"}
    n = int(round(seconds * fps))
    a = float(intensity)
    if style == "ease":
        T_br, n_br = seconds / 2.0, 2          # two slow breaths per loop (4 s each at 8 s)
    else:
        T_br, n_br = seconds / 5.0, 5          # a fighter breathes fast
    keys = []
    if style == "guard":
        from . import stance
        base = stance.plant(pose)
        P0 = {k: np.asarray(v, float) for k, v in base["p"].items()}
        Q0 = {k: np.asarray(v, float) for k, v in (base.get("pole") or {}).items()}
        if "shoulder_L" not in P0:
            for s in "LR":
                P0["shoulder_" + s] = P0["chest"] + so[s]
        if "head" not in P0:
            P0["head"] = P0["chest"] + np.array([0, -0.04, 0.26])
    for f in range(1, n + 2):
        u = ((f - 1) % n) / float(n)
        ph = 2 * math.pi * u
        # breath: in is quicker than out (a skewed sine), held a moment at the bottom
        b = math.sin(ph * n_br - 0.25 * math.sin(ph * n_br))
        inhale = 0.5 * (1 + b)
        sway = math.sin(ph)                                   # one slow weight drift per loop
        sway2 = math.sin(2 * ph + 1.0)
        if style == "ease":
            hips = np.array([-0.04 + 0.008 * sway, 0.006 * sway2, 0.0])
            fL, fR = np.array([0.14, -0.09, SOLE]), np.array([-0.10, 0.03, SOLE])
            # the right leg nearly straight (weight on it); the left, closer under the hip,
            # gets a soft knee
            zr = []
            for ft, side, k_ in ((fL, 0.1, REACH), (fR, -0.1, 0.955)):
                dxy = ft[:2] - (hips[:2] + np.array([side, 0]))
                L = 0.9 * k_
                zr.append(ft[2] + ANKLE + math.sqrt(max(L * L - dxy.dot(dxy), 0.0)))
            hips[2] = min(zr) - 0.006 * inhale
            ch = hips + np.array([0.015, -0.02 - 0.006 * inhale * a, 0.33 + 0.018 * inhale * a])
            Rh = _rz(4.0 + 1.0 * sway) @ _ry(4.0) @ _rx(-2.0)    # hip out over the right leg
            Rc = _rz(-3.0 + 0.6 * sway) @ _ry(-2.5) @ _rx(-2.0 - 2.5 * inhale * a)
            sh = {s: ch + Rc @ so[s] + np.array([0, 0.004 * inhale, 0.014 * inhale * a]) for s in "LR"}
            p = {"hips": hips, "chest": ch, "shoulder_L": sh["L"], "shoulder_R": sh["R"],
                 "foot_L": fL, "foot_R": fR}
            p["head"] = ch + _rz(-1.5 + 2.0 * math.sin(ph + 0.6)) @ np.array([0.0, -0.04, 0.26 + 0.004 * inhale])
            pole = {}
            for s in "LR":
                lat = 0.05 if s == "L" else -0.05
                hand = sh[s] + Rc @ np.array([lat, -0.04, -al * 0.93]) + np.array([0, 0, 0.012 * inhale])
                p["hand_" + s] = hand
                pole["arm_" + s] = (sh[s] + hand) / 2 + Rc @ np.array([lat * 3, 0.25, 0])
                hip = hips + _rz(4.0) @ np.array([0.1 if s == "L" else -0.1, 0, 0])
                pole["leg_" + s] = (hip + p["foot_" + s]) / 2 + np.array([0.06 if s == "L" else -0.04, -0.35, 0])
            q = {"hips": _quat(Rh), "chest": _quat(Rc),
                 "foot_L": _quat(_rz(10.0)), "foot_R": _quat(_rz(-14.0))}
            look = np.array([0.08 * math.sin(ph + 0.6), -1.0, -0.06])
        else:
            dh = a * np.array([0.012 * sway, 0.006 * sway2, -0.006 * inhale])
            dc = dh * 0.8 + a * np.array([0, -0.006 * inhale, 0.016 * inhale])
            p = {}
            for k, v in P0.items():
                if k.startswith("foot"):
                    p[k] = v
                elif k == "hips":
                    p[k] = v + dh
                elif k in ("chest", "shoulder_L", "shoulder_R"):
                    p[k] = v + dc + (np.array([0, 0, 0.006 * inhale * a]) if k != "chest" else 0)
                elif k == "head":
                    p[k] = v + dc * 0.7
                elif k.startswith("hand"):
                    p[k] = v + dc * 0.8
                else:
                    p[k] = v
            pole = {k: (v + dh * 0.5 if k.startswith("leg") else v + dc) for k, v in Q0.items()}
            q = {}
            look = np.array([0.0, -1.0, -0.05])
        key = {"frame": f, "interp": "linear", "label": "in" if b > 0 else "out",
               "p": {k: _r3(x) for k, x in p.items()},
               "pole": {k: _r3(x) for k, x in pole.items()},
               "orient": {"head": {"fwd": [round(float(x), 4) for x in look / np.linalg.norm(look)],
                                   "up": [0.0, 0.0, 1.0]}}}
        if q:
            key["q"] = {k: [round(float(x), 6) for x in v] for k, v in q.items()}
        keys.append(key)
    d = aj.new_doc(fps=fps, frame_range=(1, n + 1), leg_length=0.9,
                   name=name or f"stance_{style}_breath")
    d["q_space"] = "rest"
    d["keys"] = keys
    d["loop"] = True
    d["contacts"] = {"foot_L": [[1, n + 1]], "foot_R": [[1, n + 1]]}
    d["breath"] = {"style": style, "period_s": round(T_br, 3), "breaths_per_loop": n_br}
    d["rig"]["arm_length"] = al
    d["note"] = (f"{style} stance, breathing every {T_br:.1f} s, loops over {seconds:.0f} s "
                 f"(frame {n + 1} = frame 1)")
    return d
