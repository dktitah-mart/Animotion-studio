"""0.22: gait transitions: start from standing, stop, and a walking turn (no Blender needed).

The body travels along a root path with a speed profile; the feet are placed from it the way
the steady walk places them (a share of the stride ahead of the hips at each strike), so
steps grow while the body speeds up and shrink while it slows down. The upper body, the
pelvis bob, sway and turn are the steady walk's own (gait.make_walk with the same settings),
read at the current gait phase and scaled by the current speed, so loads, shields, spears
and speeds carry over. Where the speed is the steady one, the result equals the walk cycle
exactly, which is why:
  - "start" ends on the walk's first frame (left heel strike): play the walk loop after it;
  - "stop" begins on the walk's first frame: cut into it at the left heel strike;
  - "turn" begins and ends on the walk's first frame, the end turned by `angle` degrees.

Start: weight shift onto the right leg first (the anticipatory postural adjustment that
moves the body toward the standing leg before the first step, Breniere and Do 1986), then
three steps with the speed reaching the steady speed by the second heel strike. Stop: two
steps, the second closes beside the first, the pelvis settles over both feet. Turn: the
head looks into the turn about 0.3 s before the body (Patla 1999, Grasso 1996), the chest
leads the pelvis, the body leans into the turn by atan(v * yaw rate / g), steps of at most
about 40 degrees each.

0.38: kind "change" goes from one gait to another (walk -> combat_run, combat_run -> charge,
combat_run -> brisk with the pelvis lowered while braking, ...) over `halves` half cycles: it
begins on the first gait's first frame and ends on the second gait's first frame. Turns work
on runs too: a running turn keeps a radius (turn_radius, metres) and banks by atan(v^2/(g R)).
Steps are planned the way the joined walk planned them (doc["walk"]["plan"]), so the edges
equal the styled cycles. make_locomotion() chains them: stand -> run, run -> stand, ...

in_place=True removes the root motion: doc["root"] holds, per key, [x, y, yaw_deg] of the
root in the world (move and turn the character by it); False keeps the world path.
"""
import math

import numpy as np

from . import animjson as aj
from . import gait as _gait
from .strikes import _rz, _rx, _quat

G = 9.81


def _ry(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _qmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _nlerp(a, b, t):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.dot(a, b) < 0:
        b = -b
    q = a + (b - a) * t
    return q / np.linalg.norm(q)


def _smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


class _Cycle:
    """The steady walk read by gait phase: hips relative to the root, everything else
    relative to the hips, in the walk's own frame (facing -Y)."""

    def __init__(self, d, grade=0.0):
        w = d["walk"]
        self.n = w["frames_per_cycle"]
        self.T = self.n / float(d["fps"])
        self.v = w["speed_mps"]
        keys = d["keys"][: self.n]
        self.hips = []
        self.off = []
        self.pole = []
        self.q = []
        self.look = []
        for j, k in enumerate(keys):
            h = np.array(k["p"]["hips"], float)
            # (0.24: on a slope the root climbs with the ground: hips stay relative to it)
            root = np.array([0.0, -self.v * j / float(d["fps"]), grade * self.v * j / float(d["fps"])])
            self.hips.append(h - root)
            self.off.append({nm: np.array(x, float) - h for nm, x in k["p"].items()
                             if not nm.startswith("foot_") and nm != "hips"})
            self.pole.append({nm: np.array(x, float) - h for nm, x in k["pole"].items()
                              if nm.startswith("arm_")})
            self.q.append({nm: np.array(x, float) for nm, x in k["q"].items() if nm in ("hips", "chest")})
            self.look.append(np.array(k["orient"]["head"]["fwd"], float))
        self.mean_hips = np.mean(self.hips, axis=0)
        self.mean_off = {nm: np.mean([o[nm] for o in self.off], axis=0) for nm in self.off[0]}
        self.mean_pole = {nm: np.mean([o[nm] for o in self.pole], axis=0) for nm in self.pole[0]}
        self.mean_q = {}
        for nm in ("hips", "chest"):
            acc = np.zeros(4)
            for q in self.q:
                acc += q[nm] if np.dot(q[nm], self.q[0][nm]) >= 0 else -q[nm]
            self.mean_q[nm] = acc / np.linalg.norm(acc)

    def at(self, phase, a):
        """Hips (relative to the root), offsets, arm poles, hips/chest rotations and the look
        at gait phase `phase` (cycles), the walk's motion scaled by a (0 = still, 1 = walk)."""
        x = (phase % 1.0) * self.n
        j0 = int(math.floor(x)) % self.n
        j1 = (j0 + 1) % self.n
        t = x - math.floor(x)
        hips = self.hips[j0] * (1 - t) + self.hips[j1] * t
        hips = self.mean_hips + a * (hips - self.mean_hips)
        off = {nm: self.mean_off[nm] + a * (self.off[j0][nm] * (1 - t) + self.off[j1][nm] * t - self.mean_off[nm])
               for nm in self.mean_off}
        pole = {nm: self.mean_pole[nm] + a * (self.pole[j0][nm] * (1 - t) + self.pole[j1][nm] * t - self.mean_pole[nm])
                for nm in self.mean_pole}
        q = {nm: _nlerp(self.mean_q[nm], _nlerp(self.q[j0][nm], self.q[j1][nm], t), a) for nm in self.mean_q}
        look = self.look[j0] * (1 - t) + self.look[j1] * t
        look = np.array([0.0, -1.0, -0.12]) + a * (look - np.array([0.0, -1.0, -0.12]))
        return hips, off, pole, q, look


def make_transition(kind="start", angle=90.0, fps=30, in_place=True, name=None, to=None,
                    halves=None, turn_radius=4.0, **walk_kw):
    """kind "start" | "stop" | "turn" (angle in degrees, + = left) | "change" (0.38: to = the
    walk settings to change into, e.g. {"gait": "combat_run"}; halves = half cycles spent
    changing, even, 4 by default). walk_kw: the walk's own settings (gait, speed, load,
    cycle_s, step_m, arm_length, shoulder_offset, ...); the transition joins that walk.
    Returns an anim doc with doc["transition"] and doc["root"]."""
    if kind not in ("start", "stop", "turn", "change"):
        raise ValueError("kind: start | stop | turn | change")
    if kind == "change" and not to:
        raise ValueError("kind change needs to={...}: the walk settings to change into")
    walk_kw = {k: v for k, v in walk_kw.items() if k not in ("cycles", "variation", "seed", "in_place")}
    if walk_kw.get("stairs"):
        raise ValueError("transitions on stairs: not yet (slopes work)")
    # 0.24: on a slope (degrees, + uphill along -Y) the ground is the plane z = -grade * y;
    # the feet stand on it, the root climbs with it, and the walk joined is the slope walk
    slope = float(walk_kw.get("slope") or 0.0)
    gnd = _gait._ground(slope, None, 0.17, 0.29) if slope else None
    grade = gnd["grade"] if gnd else 0.0

    def zg(x, y):
        return -grade * y

    steady = _gait.make_walk(fps=fps, in_place=False, cycles=1, **walk_kw)
    rf = _gait._rig_foot(walk_kw.get("foot"), slope)
    running = bool(steady["walk"].get("running"))
    if running and kind in ("start", "stop"):
        raise ValueError("a run starts and stops through a walk: use make_locomotion"
                         " (stand -> brisk -> run, run -> brisk -> stand)")
    C = _Cycle(steady, grade)
    T, v0, n = C.T, C.v, C.n

    def _sp(kw_, g_):
        sp_ = _gait._speed_params(kw_.get("speed"), kw_.get("gait"), kw_.get("step_m", 0.62),
                                  kw_.get("cycle_s", 1.1))
        return _gait._ground_sp(sp_, g_) if g_ else sp_
    sp = _sp(walk_kw, gnd)
    # a turn on a slope ends in the walk of its new heading: the grade along that heading
    # (a half turn: the opposite slope; a quarter turn: level, the feet still on the slope)
    steady1, C1, sp1, slope1 = steady, C, sp, slope
    if kind == "turn" and gnd:
        slope1 = round(math.degrees(math.atan(grade * math.cos(math.radians(float(angle))))), 2)
        slope1 = slope1 if abs(slope1) >= 0.05 else 0.0
        g1 = _gait._ground(slope1, None, 0.17, 0.29) if slope1 else None
        steady1 = _gait.make_walk(fps=fps, in_place=False, cycles=1, **dict(walk_kw, slope=slope1))
        C1 = _Cycle(steady1, g1["grade"] if g1 else 0.0)
        sp1 = _sp(walk_kw, g1)
    if kind == "change":
        # the second gait: the same settings, its own gait and speed
        kw1 = dict({k: v for k, v in walk_kw.items() if k not in ("gait", "speed")}, **to)
        steady1 = _gait.make_walk(fps=fps, in_place=False, cycles=1, **kw1)
        C1 = _Cycle(steady1, grade)
        sp1 = _sp(kw1, gnd)
        running = running or bool(steady1["walk"].get("running"))
    blend = C1 is not C
    # 0.38: the steps are planned as the walk planned them (its style, march, kit)
    plan, plan1 = steady["walk"]["plan"], steady1["walk"]["plan"]
    # the flat-foot point at a strike, ahead of the root (as gait.make_walk places it)
    ahead = plan["strike_ahead"]
    feet_x = plan["feet_x"]
    stance_f = plan["fk"]["stance"]
    sw_dur = (1 - stance_f) * T                     # swing time
    toe = {"L": plan["toe_out"], "R": -plan["toe_out"]}
    load = walk_kw.get("load")
    e = None
    if load:
        from . import load as _load
        e = _load.effects(load, walk_kw.get("body_kg", 70.0))

    def _fk(sp_, st_):
        f_ = dict(stance=st_, strike_pitch=sp_["strike_pitch"], push_pitch=sp_["push_pitch"],
                  lift=sp_["lift"], flat_at=sp_["flat_frac"] * (0.62 + sp_["stance_add"]),
                  rise_at=sp_["rise_frac"] * (0.62 + sp_["stance_add"]), lift_at=sp_["lift_at"],
                  lift_w=sp_["lift_w"])
        if e:
            f_["strike_pitch"] *= e["strike_pitch_scale"]
            f_["push_pitch"] += e["push_pitch_add"]
        return f_
    fk = dict(plan["fk"])
    T1, v1 = T, v0
    feet_x1, toe1 = feet_x, dict(toe)
    if blend:
        T1, v1 = C1.T, C1.v
        fk1 = dict(plan1["fk"])
        ahead1 = plan1["strike_ahead"]
        feet_x1, toe1 = plan1["feet_x"], {"L": plan1["toe_out"], "R": -plan1["toe_out"]}
    h = T / 2.0
    # ---- plan: speed v(t), heading psi(t), strikes [(side, t)], phase anchors
    if kind == "start":
        t_apa = 0.35                                 # weight shift before the first toe-off
        t1 = t_apa + sw_dur                          # L1 strike
        t2, t3 = t1 + h, t1 + 2 * h                  # R2, L3 (= the walk's first frame)
        t_end = t3
        ta, tb = 0.12, t2
        vfun = lambda t: v0 * _smooth((t - ta) / (tb - ta))
        psi_f = lambda t: 0.0
        strikes = [("L", t1), ("R", t2), ("L", t3)]
    elif kind == "stop":
        t1 = h                                       # R1 strike (shorter)
        t2 = t1 + 1.15 * h                           # L2 closes beside R1
        t_end = t2 + 0.75
        ta, tb = 0.12 * T, t2 + 0.1
        vfun = lambda t: v0 * (1 - _smooth((t - ta) / (tb - ta)))
        psi_f = lambda t: 0.0
        strikes = [("R", -h), ("L", 0.0), ("R", t1), ("L", t2)]
    elif kind == "change":
        H = int(halves or 4)
        if H < 4 or H % 2:
            raise ValueError("halves: an even number of half cycles, 4 or more")
        # the half steps go from the first gait's to the second's, the last one is the second's
        # the first half step is the first gait's, the last the second's: the swing foot at
        # either end goes where that gait sends it (a run's foot is in the air at the strike);
        # between them speed, timing and steps change together, by half steps
        dur = [0.5 * (T + (T1 - T) * _smooth((i - 0.5) / float(H - 2))) for i in range(H)]
        # the end lands on a frame (the last frame is the second gait's first): the middle
        # half steps take up the rounding
        mid_ = sum(dur[1:-1])
        want = round(sum(dur) * fps) / float(fps) - dur[0] - dur[-1]
        dur = [dur[0]] + [x * want / mid_ for x in dur[1:-1]] + [dur[-1]]
        st_t = [0.0]
        for x in dur:
            st_t.append(st_t[-1] + x)
        t_end = st_t[-1]
        ta, tb = st_t[1], st_t[-2]
        _hi = list(range(H + 1))
        _wch = lambda t: _smooth((float(np.interp(t, st_t, _hi)) - 1.0) / float(H - 2))
        vfun = lambda t: v0 + (v1 - v0) * _wch(t)
        psi_f = lambda t: 0.0
        strikes = [("R", -h)] + [("L" if i % 2 == 0 else "R", st_t[i]) for i in range(H + 1)]
    else:
        th = float(angle)
        H = max(2, int(math.ceil(abs(th) / 40.0)))   # half cycles spent turning
        if running:
            # 0.38: a run turns on a radius (the bank follows from it: atan(v^2 / (g R)))
            arc = float(turn_radius) * math.radians(abs(th))
            H = max(2, int(math.ceil(1.5 * arc / v0 / h)))
        H += 1                                       # then half a cycle straight
        if H % 2:
            H += 1                                   # end on a left heel strike
        t_end = H * h
        ta, tb = 0.1 * T, (H - 1) * h
        st_t = [i * h for i in range(H + 1)]
        if blend:                                    # the half steps change to the new walk's
            st_t = [0.0]
            for i in range(H):
                st_t.append(st_t[-1] + 0.5 * (T + (T1 - T) * _smooth((i + 0.5) / H)))
            t_end = st_t[-1]
            tb = st_t[-2]
        vfun = lambda t: v0 * (1.0 - 0.12 * math.sin(math.pi * min(1.0, max(0.0, (t - ta) / (tb - ta)))))
        if blend:
            vfun = lambda t: ((v0 + (v1 - v0) * _smooth((t - ta) / (tb - ta)))
                              * (1.0 - 0.12 * math.sin(math.pi * min(1.0, max(0.0, (t - ta) / (tb - ta))))))
        psi_f = lambda t: th * _smooth((t - ta) / (tb - ta))
        strikes = [("R", -h)] + [("L" if i % 2 == 0 else "R", st_t[i]) for i in range(H + 1)]
    if running and kind in ("change", "turn"):
        # a run is in the air at the left strike: the steps after the end are planned too,
        # so the right foot is where the run has it on the last frame
        T_e = T1
        strikes += [("R", t_end + 0.5 * T_e), ("L", t_end + T_e)]
    wb = (lambda t: _smooth((t - ta) / (tb - ta))) if blend else (lambda t: 0.0)
    if kind == "change":
        wb = _wch

    def fk_at(t):
        if not blend:
            return fk
        w_ = wb(t)
        return {k: (fk1[k] if w_ >= 0.5 else fk[k]) if isinstance(fk[k], bool)
                else fk[k] + (fk1[k] - fk[k]) * w_ for k in fk}
    # ---- integrate the root
    dt = 1.0 / (4 * fps)
    t_lo = min(min(t for _, t in strikes), 0.0) - T
    t_hi = max(max(t for _, t in strikes), t_end) + 1.0
    ts = np.arange(t_lo, t_hi + dt, dt)
    vs = np.array([v0 if (kind != "start" and t < 0) else (0.0 if t < 0 else vfun(t)) for t in ts])
    ps = np.array([psi_f(max(t, 0.0)) for t in ts])
    dirs = np.stack([np.sin(np.radians(ps)), -np.cos(np.radians(ps))], 1)
    xy = np.concatenate([[[0.0, 0.0]], np.cumsum((vs[:-1, None] * dirs[:-1] + vs[1:, None] * dirs[1:]) * 0.5 * dt, 0)])
    xy -= xy[np.argmin(np.abs(ts))]                  # root at the origin at t = 0
    root = lambda t: np.array([np.interp(t, ts, xy[:, 0]), np.interp(t, ts, xy[:, 1])])
    vel = lambda t: float(np.interp(t, ts, vs))
    psi = lambda t: float(np.interp(t, ts, ps))
    # ---- footsteps: [t_on, t_off, pos(3), yaw]
    steps = {"L": [], "R": []}
    if kind == "start":
        for s in "LR":
            sgn = 1 if s == "L" else -1
            pos = np.array([sgn * feet_x, 0.0, 0.0])
            steps[s].append([None, None, pos, toe[s]])
    for s, t in strikes:
        sgn = 1 if s == "L" else -1
        r, a_ = root(t), psi(t)
        sc = vel(t) / v0
        ah_ = ahead
        if blend:
            sc = vel(t) / (v0 + (v1 - v0) * wb(t))
            ah_ = ahead + (ahead1 - ahead) * wb(t)
        R = _rz(a_)
        fx_, to_ = feet_x, toe[s]
        if blend:
            fx_ = feet_x + (feet_x1 - feet_x) * wb(t)
            to_ = toe[s] + (toe1[s] - toe[s]) * wb(t)
        loc = np.array([sgn * fx_, -ah_ * sc, 0.0])
        pos = np.array([r[0], r[1], 0.0]) + R @ loc
        steps[s].append([t, None, pos, a_ + to_])
    if kind == "stop":
        # the closing step lands beside the other foot
        Rl = steps["R"][-1]
        a_ = Rl[3] - toe["R"]
        steps["L"][-1][2] = Rl[2] + _rz(a_) @ np.array([2 * feet_x, 0.0, 0.0])
        steps["L"][-1][3] = a_ + toe["L"]
    for s in "LR":
        st = steps[s]
        for i, e_ in enumerate(st):
            if i + 1 < len(st):                      # toe-off a swing before the next strike
                t_n = st[i + 1][0]
                e_[1] = t_n - ((1 - fk_at(t_n)["stance"]) * (T + (T1 - T) * wb(t_n)) if blend else sw_dur)
    # the start's first foot lifts after the weight shift
    if kind == "start":
        steps["L"][0][1] = t_apa
        steps["R"][0][1] = steps["R"][1][0] - sw_dur
    # ---- gait phase: left strikes at whole cycles, right at halves; the last strike of the
    # start (and the first of the stop and the turn) is phase 0 of the walk
    anchors = []
    for s in "LR":
        for e_ in steps[s]:
            if e_[0] is not None:
                anchors.append((e_[0], s))
    anchors.sort()
    ref_t = t3 if kind == "start" else 0.0
    # number the strikes in order, phase 0 at ref_t
    i_ref = min(range(len(anchors)), key=lambda i: abs(anchors[i][0] - ref_t))
    ph = [(t, 0.5 * (i - i_ref)) for i, (t, s) in enumerate(anchors)]
    pt = [p[0] for p in ph]
    pv = [p[1] for p in ph]

    def phase(t):
        if t <= pt[0]:
            return pv[0] - (pt[0] - t) / T
        if t >= pt[-1]:
            return pv[-1] + (t - pt[-1]) / T
        return float(np.interp(t, pt, pv))

    def foot(s, t):
        st = steps[s]
        fk = fk_at(t)
        stance_f = fk["stance"]
        sd = stance_f * (T + (T1 - T) * wb(t))       # nominal stance time
        i = 0
        for j, e_ in enumerate(st):
            if e_[0] is None or e_[0] <= t:
                i = j
        on_t, off_t, pos, yaw = st[i]
        x, y = pos[0], pos[1]
        if off_t is not None and t >= off_t and i + 1 < len(st):
            nx = st[i + 1]
            u = stance_f + (1 - stance_f) * min(1.0, (t - off_t) / max(1e-6, nx[0] - off_t))
            p, R, on = _gait._foot_state(u, x, yaw, 0.0, y, nxt=(nx[2][0], nx[3], nx[2][1]),
                                         gz=(zg(x, y), zg(nx[2][0], nx[2][1]), None), slope=slope, **fk)
            return p, R, False
        if on_t is None:                             # standing: flat until the heel rises
            u = fk["flat_at"] + 0.02 if off_t is None else stance_f - (off_t - t) / sd * stance_f
            u = max(fk["flat_at"] + 0.02, u)
        else:
            u = stance_f * (t - on_t) / sd
            if off_t is None:                        # the last stance
                if kind == "stop":                   # stays on a flat foot
                    u = min(u, fk["flat_at"] + 0.02)
            else:
                u = stance_f - (off_t - t) / (off_t - on_t) * stance_f
        u = min(u, stance_f - 1e-6)
        p, R, on = _gait._foot_state(u, x, yaw, 0.0, y, gz=(zg(x, y), zg(x, y), None), slope=slope, **fk)
        return p, R, True

    # ---- frames
    t0 = 0.0
    F = int(round((t_end - t0) * fps)) + 1
    frames = [t0 + i / float(fps) for i in range(F)]
    raw = []
    for t in frames:
        a = min(1.0, vel(t) / v0)
        if blend:
            a = min(1.0, vel(t) / (v0 + (v1 - v0) * wb(t)))
        if kind == "stop":
            a = min(1.0, max(a, 0.0))
        r, ps_ = root(t), psi(t)
        phs = phase(t)
        hp, off, pole, q, look = C.at(phs, a)
        if blend and wb(t) > 0:
            w_ = wb(t)
            hp1, off1, pole1, q1, look1 = C1.at(phs, a)
            hp = hp + (hp1 - hp) * w_
            off = {k: off[k] + (off1[k] - off[k]) * w_ for k in off}
            pole = {k: pole[k] + (pole1[k] - pole[k]) * w_ for k in pole}
            q = {k: _nlerp(q[k], q1[k], w_) for k in q}
            look = look + (look1 - look) * w_
        if kind == "change" and v1 < v0:
            # braking: the pelvis sinks while the legs take the speed out (0.38)
            hp = hp + np.array([0.0, 0.0, -0.035 * math.sin(math.pi * wb(t))])
        apa = 0.0
        if kind == "start":
            apa = -0.032 * math.sin(math.pi * min(1.0, t / (t_apa + 0.25)))   # onto the right leg
        hp = hp + np.array([apa * (1 - a), 0.0, (1 - a) * 0.012])
        Rp = _rz(ps_)
        hips = np.array([r[0], r[1], zg(r[0], r[1])]) + Rp @ hp
        feet = {s: foot(s, t) for s in "LR"}
        raw.append((t, a, r, ps_, phs, hips, off, pole, q, look, feet))
    # settle the stop: the pelvis comes over the middle of both feet
    if kind == "stop":
        L2, R1 = steps["L"][-1][2], steps["R"][-1][2]
        mid = 0.5 * (L2 + R1)
        t_l = steps["L"][-1][0]
        fixed = []
        for (t, a, r, ps_, phs, hips, off, pole, q, look, feet) in raw:
            w = _smooth((t - (t_l - 0.3)) / 0.8)
            tgt = np.array([mid[0], mid[1], hips[2]]) + _rz(ps_) @ np.array([0.0, -0.02, 0.0])
            hips = hips * (1 - w) + np.array([tgt[0], tgt[1], hips[2]]) * w
            r2 = np.array(r) * (1 - w) + mid[:2] * w
            fixed.append((t, a, r2, ps_, phs, hips, off, pole, q, look, feet))
        raw = fixed
    # never over-stretch a standing leg (as in the walk)
    hz = []
    for (t, a, r, ps_, phs, hips, off, pole, q, look, feet) in raw:
        z = hips[2]
        for s, (p, R, on) in feet.items():
            hj = hips + _rz(ps_) @ np.array([0.1 if s == "L" else -0.1, 0, 0])
            ankle = rf(p, R) if rf else p + R @ np.array([0, 0, _gait.ANKLE])
            d = ankle - hj
            horiz = math.hypot(d[0], d[1])
            L = 0.9 * (plan["reach"] + (plan1["reach"] - plan["reach"]) * wb(t))
            if on or p[2] < zg(p[0], p[1]) + _gait.SOLE + 0.03:
                z = min(z, ankle[2] + math.sqrt(max(L * L - horiz * horiz, 0.0)))
        hz.append(z)
    hz = np.array(hz)
    hz0 = np.array([x[5][2] for x in raw])
    for _ in range(3):
        pad = np.concatenate([[hz[0]], hz, [hz[-1]]])
        hz = np.minimum(hz, 0.25 * pad[:-2] + 0.5 * hz + 0.25 * pad[2:])
        pad = np.concatenate([[hz[0]], hz, [hz[-1]]])
        hz = 0.25 * pad[:-2] + 0.5 * hz + 0.25 * pad[2:]
    hz = np.where(np.abs(hz - hz0) < 1e-4, hz0, hz)
    # the frames that join the walk take the walk's own pelvis height (no pop at the cut)
    # (on a slope: over the ground under the root there)
    z_walk = float(steady["keys"][0]["p"]["hips"][2])
    z_walk1 = float(steady1["keys"][0]["p"]["hips"][2])
    joins = {"start": [len(hz) - 1], "stop": [0], "turn": [0, len(hz) - 1], "change": [0, len(hz) - 1]}[kind]
    for j in joins:
        zw = (z_walk1 if j == len(hz) - 1 and kind in ("turn", "change") else z_walk) + zg(*raw[j][2])
        for i in range(len(hz)):
            w = 1.0 - _smooth(abs(i - j) / 8.0)
            hz[i] = hz[i] * (1 - w) + zw * w
    # ---- keys
    keys, on_frames, root_out = [], {"L": [], "R": []}, []
    dps = np.gradient([x[3] for x in raw], 1.0 / fps)          # heading rate, deg/s
    for i, (t, a, r, ps_, phs, hips, off, pole, q, look, feet) in enumerate(raw):
        f = i + 1
        hips = hips.copy()
        hips[2] = hz[i]
        Rp = _rz(ps_)
        # leads: the chest a little, the head about 0.3 s ahead into the turn
        lead_c = psi(t + 0.1) - ps_
        lead_h = psi(t + 0.3) - ps_
        lean = math.degrees(math.atan(vel(t) * math.radians(dps[i]) / G))   # into the turn
        Rl = _ry(lean)
        p = {"hips": hips}
        ch_off = Rl @ off["chest"]
        ch = hips + Rp @ ch_off
        p["chest"] = ch
        Rcl = _rz(lead_c)
        for nm, o in off.items():
            if nm in ("chest",):
                continue
            o2 = Rl @ o
            rel = o2 - ch_off
            if nm == "head":
                rel = _rz(lead_h) @ rel
            else:
                rel = Rcl @ rel
            p[nm] = ch + Rp @ rel
        qq = {"hips": _quat(Rp @ _qmat(q["hips"])),
              "chest": _quat(Rp @ _rz(lead_c) @ Rl @ _qmat(q["chest"]))}
        poles = {}
        for nm, o in pole.items():
            rel = Rcl @ (Rl @ o - ch_off)
            poles[nm] = ch + Rp @ rel
        for s, (fp, R, on) in feet.items():
            p["foot_" + s] = rf(fp, R) if rf else fp
            qq["foot_" + s] = _quat(R)
            if on:
                on_frames[s].append(f)
            # 0.38: the knee pole as the walk sets it (from the hip joint, along the foot,
            # out a little on the march), so the transition's ends equal the walk's frames
            Mh = _qmat(q["hips"])
            yaw_h = math.degrees(math.atan2(Mh[1, 0], Mh[0, 0]))
            hj = hips + Rp @ _rz(yaw_h) @ np.array([0.1 if s == "L" else -0.1, 0, 0])
            fwd = R @ np.array([0.0, -1.0, 0.0])
            yaw_f = math.degrees(math.atan2(fwd[0], -fwd[1]))
            ko = (0.045 if s == "L" else -0.045) if fk_at(t).get("bold") else 0.0
            poles["leg_" + s] = (hj + fp) / 2 + _rz(yaw_f) @ np.array([ko, -0.36, 0.0])
        lk = Rp @ _rz(lead_h) @ look
        if in_place:
            Ri = _rz(-ps_)
            o3 = np.array([r[0], r[1], zg(r[0], r[1])])   # (the root climbs on a slope)
            p = {k: Ri @ (x - o3) for k, x in p.items()}
            poles = {k: Ri @ (x - o3) for k, x in poles.items()}
            qq = {k: _quat(Ri @ _qmat(v_)) for k, v_ in qq.items()}
            lk = Ri @ lk
        root_out.append([round(float(r[0]), 4), round(float(r[1]), 4), round(float(ps_), 3)])
        keys.append({"frame": f, "interp": "linear", "label": _label(kind, t, steps, f, F),
                     "p": {k: [round(float(c), 5) for c in x] for k, x in p.items()},
                     "q": {k: [round(float(c), 6) for c in v_] for k, v_ in qq.items()},
                     "pole": {k: [round(float(c), 5) for c in x] for k, x in poles.items()},
                     "orient": {"head": {"fwd": [round(float(c), 4) for c in lk / np.linalg.norm(lk)],
                                         "up": [0.0, 0.0, 1.0]}}})
    d = aj.new_doc(fps=fps, frame_range=(1, F), leg_length=0.9,
                   name=name or (f"{steady['walk'].get('gait') or 'walk'}_to_{steady1['walk'].get('gait') or 'walk'}"
                                 if kind == "change" else
                                 f"walk_{kind}" + (f"_{int(round(angle))}" if kind == "turn" else "")))
    d["q_space"] = "rest"
    d["keys"] = keys
    d["loop"] = False
    d["contacts"] = {"foot_" + s: _gait._ranges(on_frames[s]) for s in "LR"}
    d["toe_roll"] = True                     # 0.25: the toes bend at push-off (animio.apply_pose)
    d["root"] = root_out
    d["rig"]["arm_length"] = steady["rig"]["arm_length"]
    d["rig"]["hip_drop"] = 0.0                    # 0.26: as in the walk (hips level with the hip joints)
    if steady.get("spine_rest"):
        d["spine_rest"] = steady["spine_rest"]    # 0.27: the rig's own spine curve, as in the walk
    if steady.get("arm_bend_min"):
        d["arm_bend_min"] = steady["arm_bend_min"]
    if steady.get("live"):
        d["live"] = steady["live"]               # 0.28: the liveliness sliders it was made with
    step_len = []
    allst = sorted([(e_[0], s, e_[2]) for s in "LR" for e_ in steps[s] if e_[0] is not None], key=lambda x: x[0])
    for (ta_, sa, pa), (tb_, sb, pb) in zip(allst, allst[1:]):
        step_len.append(round(float(np.linalg.norm((pb - pa)[:2])), 3))
    d["transition"] = {"kind": kind, "angle_deg": float(angle) if kind == "turn" else 0.0,
                       "joins": steady["note"].split(":")[0], "speed_mps": round(v0, 4),
                       "in_place": bool(in_place), "step_lengths_m": step_len,
                       "seconds": round((F - 1) / float(fps), 3),
                       "walk_frame_1_at": {"start": F, "stop": 1, "turn": [1, F], "change": [1, F]}[kind]}
    d["transition"]["running"] = [bool(steady["walk"].get("running")), bool(steady1["walk"].get("running"))]
    if kind == "change":
        d["transition"]["joins_end"] = steady1["note"].split(":")[0]
        d["transition"]["speed_end_mps"] = round(v1, 4)
        d["transition"]["halves"] = H
    if kind == "turn" and running:
        d["transition"]["turn_radius_m"] = float(turn_radius)
        d["transition"]["bank_deg"] = round(math.degrees(math.atan(v0 * v0 / (G * float(turn_radius)))), 1)
    if steady.get("load"):
        d["load"] = steady["load"]
    if rf:
        d["transition"]["foot"] = steady["walk"]["foot"]
    if gnd:
        d["transition"]["ground"] = {"kind": "slope", "slope_deg": slope, "grade": round(grade, 4)}
        if kind == "turn":
            d["transition"]["ground"]["end_slope_deg"] = slope1
            d["transition"]["joins_end"] = steady1["note"].split(":")[0]
    what = {"start": "start from standing into the walk (the last frame is the walk's first)",
            "stop": "stop from the walk (the first frame is the walk's first), feet together",
            "turn": f"walking turn of {angle:+.0f} degrees (first and last frames are the walk's first)",
            "change": "gait change (the first frame is the first gait's first, the last the second's)"}[kind]
    d["note"] = (f"{what}; {len(step_len) + (1 if kind == 'start' else 0)} steps, {(F - 1) / fps:.2f} s, "
                 + ("in place: move the root by doc['root'] [x, y, yaw]" if in_place else "travelling"))
    return d


def _label(kind, t, steps, f, F):
    for s in "LR":
        for e_ in steps[s]:
            if e_[0] is not None and abs(e_[0] - t) < 0.5 / 30:
                return s + " heel strike"
    if f == 1:
        return kind + " begin"
    if f == F:
        return kind + " end"
    return ""


def _runs(walk_kw):
    return bool(_gait.make_walk(**dict(walk_kw, in_place=False, cycles=1))["walk"]["running"])


def make_locomotion(frm="stand", to="combat_run", fps=30, name=None, halves=4, walk_gait="brisk",
                    speed_from=None, speed_to=None, **walk_kw):
    """0.38: from one way of moving to another, in place, as one clip: frm / to = "stand" or a
    gait ("walk", "brisk", "jog", "combat_run", "charge"). A run starts and stops through a
    walk (walk_gait): stand -> run is a start into it, then the change into the run; run ->
    stand is braking into it (2 steps, the pelvis low), then its stop. speed_from / speed_to:
    the speeds of the two gaits (m/s), as make_walk's speed. walk_kw: the rest of the walk
    settings (load, shield_carry, weapon_carry, arms, ...), the same for every part. The first
    frame is the first gait's first (or standing), the last the second gait's first (or
    standing); doc["transition"]["parts"] says which frames each part has."""
    if frm == to:
        raise ValueError("frm and to are the same")
    walk_kw = {k: v for k, v in walk_kw.items() if k not in ("gait", "speed")}

    def g(x, v):
        return dict(gait=x, **({"speed": v} if v else {}))
    parts = []
    if frm == "stand":
        g1 = g(to, speed_to)
        if _runs(dict(walk_kw, **g1)):
            parts += [("start", g(walk_gait, None), None), ("change", g(walk_gait, None), g1)]
        else:
            parts += [("start", g1, None)]
    elif to == "stand":
        g0 = g(frm, speed_from)
        if _runs(dict(walk_kw, **g0)):
            parts += [("change", g0, g(walk_gait, None)), ("stop", g(walk_gait, None), None)]
        else:
            parts += [("stop", g0, None)]
    else:
        parts += [("change", g(frm, speed_from), g(to, speed_to))]
    docs = []
    for kind, a, b in parts:
        kw = dict(walk_kw, **a)
        if kind == "change":
            docs.append(make_transition("change", fps=fps, in_place=True, to=b, halves=halves, **kw))
        else:
            docs.append(make_transition(kind, fps=fps, in_place=True, **kw))
    d = chain(docs, name=name or f"{frm}_to_{to}")
    d["transition"]["from"], d["transition"]["to"] = frm, to
    return d


def chain(docs, name=None):
    """0.38: in-place transitions one after another (each begins on the frame the one before
    ends on): one clip, the root motion composed, the contacts joined."""
    import copy
    out = copy.deepcopy(docs[0])
    keys, root = out["keys"], out["root"]
    on = {s: set(f for a, b in out["contacts"].get("foot_" + s, []) for f in range(a, b + 1)) for s in "LR"}
    parts = [{"kind": out["transition"]["kind"], "frames": [1, len(keys)], "joins": out["transition"]["joins"],
              "running": out["transition"].get("running")}]
    for d in docs[1:]:
        off = len(keys) - 1
        x0, y0, a0 = root[-1]
        Rb = _rz(a0)
        for k, r in zip(d["keys"][1:], d["root"][1:]):
            k = copy.deepcopy(k)
            k["frame"] = k["frame"] + off
            keys.append(k)
            xy = Rb @ np.array([r[0], r[1], 0.0])
            root.append([round(float(x0 + xy[0]), 4), round(float(y0 + xy[1]), 4), round(float(a0 + r[2]), 3)])
        for s in "LR":
            for a, b in d["contacts"].get("foot_" + s, []):
                on[s].update(f + off for f in range(a, b + 1))
        parts.append({"kind": d["transition"]["kind"], "frames": [off + 1, len(keys)],
                      "joins": d["transition"].get("joins_end", d["transition"]["joins"]),
                      "running": d["transition"].get("running")})
        if d["transition"].get("step_lengths_m"):
            out["transition"]["step_lengths_m"] = out["transition"].get("step_lengths_m", []) + d["transition"]["step_lengths_m"]
    F = len(keys)
    out["frame_range"] = [1, F]
    out["contacts"] = {"foot_" + s: _gait._ranges(sorted(on[s])) for s in "LR"}
    out["transition"].update({"kind": "chain", "parts": parts, "seconds": round((F - 1) / float(out["fps"]), 3),
                              "walk_frame_1_at": [1, F]})
    if name:
        out["name"] = name
    out["note"] = (" -> ".join(p["kind"] for p in parts) + f"; {(F - 1) / out['fps']:.2f} s, in place: "
                   "move the root by doc['root'] [x, y, yaw]")
    return out
