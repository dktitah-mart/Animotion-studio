"""Cascadeur Lite 0.45: a death (fall) clip made game-ready on the exported GLB, in body.glb space.

A ragdoll fall knows nothing of the game's joint limits, of the floor under a carried prop, or of
the body's own skin. fix_fall() takes the exported clip and, frame by frame:

1. every limited joint into the game's limits (joint_limits.gd), eased over time (their After 0.44
   item 6: the right shoulder 90 deg over on frames 53-58);
2. the right forearm and hand out of the chest: the upper arm swung out at the shoulder, as little as
   clears (item 6: frames 20-35);
3. the scutum above the ground: the shield arm swung at the shoulder, as little as clears (item 6:
   the board under the ground on frames ~25-58);
4. the start exactly on the base pose (reen_guard_k), eased into the fall over `blend` frames;
5. the whole body (skin and props) standing or lying on the floor: the hips moved up or down so the
   lowest point is on the sole floor (none under it, no frame floating).

The clip is rewritten in place. Returns a report."""
import math

import numpy as np

from . import gamepack as gp
from . import poses

ARM_SWING = {"R": "RightArm", "L": "LeftArm"}
AXES = [np.array(a, float) for a in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]


def _smoothstep(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def _align(Q):
    Q = np.array(Q, float)
    for k in range(1, len(Q)):
        if Q[k] @ Q[k - 1] < 0:
            Q[k] = -Q[k]
    return Q


def _gauss(X, sigma, fixed=()):
    X = np.asarray(X, float)
    n = len(X)
    out = X.copy()
    for i in range(n):
        if i in fixed:
            continue
        w = np.exp(-0.5 * ((np.arange(n) - i) / sigma) ** 2)
        out[i] = (w[:, None] * X).sum(0) / w.sum() if X.ndim == 2 else (w * X).sum() / w.sum()
    return out


def _slerp(a, b, w):
    a, b = gp._n(a), gp._n(b)
    if a @ b < 0:
        b = -b
    d = float(np.clip(a @ b, -1, 1))
    if d > 0.9995:
        return gp._n(a + (b - a) * w)
    th = math.acos(d)
    return gp._n((math.sin((1 - w) * th) * a + math.sin(w * th) * b) / math.sin(th))


def _swing_local(body, g, L, bone, R):
    """The local quaternion of `bone` after turning it by the world rotation R about its head."""
    i = body.names[bone]
    Gp = g[body.par[i]][:3, :3]
    Gb = g[i][:3, :3]
    Pn = gp._ortho(Gp)
    Bn = gp._ortho(Gb)
    return gp._n(gp.mat_quat(Pn.T @ R @ Bn))


def _rot(axis, deg):
    return gp.quat_mat(gp.q_axis(axis, math.radians(deg)))


def clamp_cont(lim, bone, q, prev_tw=None):
    """lim.clamp, but a twist past its limit goes to the bound nearer the frame before's twist
    (no half-turn flip where the twist wraps round)."""
    J = lim.J[bone]
    q = gp._n(np.asarray(q, float))
    _fl, _ab, tw = lim.angles(bone, q)
    tm = J["lim"][4]
    if abs(tw) > tm and prev_tw is not None:
        bnd = min((tm, -tm), key=lambda b_: abs(((b_ - prev_tw) + 180.0) % 360.0 - 180.0))
        d = gp._n(gp.q_rot(q, J["c"]))
        q = gp._n(gp.q_mul(gp.q_axis(d, math.radians(bnd - tw)), q))
    return lim.clamp(bone, q)


def clamp_seq(lim, bone, i, L, frames):
    prev = None
    for k in frames:
        L[k][i][1] = clamp_cont(lim, bone, L[k][i][1], prev)
        prev = lim.angles(bone, L[k][i][1])[2]


def held_smooth(P, need, keep, hold=2, sigma=1.5):
    """Per-frame parameter vectors P (n, d) of a fix, zero where no fix: held over +-hold frames
    (the largest fix nearby), eased with a gaussian, zero on `keep`."""
    n = len(P)
    held = np.zeros_like(P)
    for k in range(n):
        ks = [m for m in range(max(0, k - hold), min(n, k + hold + 1)) if m in need]
        if ks:
            held[k] = P[max(ks, key=lambda m: need[m])]
    sm = _gauss(held, sigma, fixed=tuple(keep))
    for k in keep:
        if 0 <= k < n:
            sm[k] = 0.0
    return sm


def fix_fall(clip_glb, body, base_pose, props, blend=7, floor=None, skin_tol=0.012, out_glb=None):
    """props: {item: model_glb} seated by the game's rule (gp.ITEMS sockets)."""
    floor = gp.FLOOR if floor is None else floor
    lim = gp.Limits(body)
    clip = gp.Clip(clip_glb, body)
    n = clip.n_frames
    L = [body.locals_at(clip, k / gp.FPS) for k in range(n)]
    P0 = poses.locals_of(body, poses.load(*base_pose) if isinstance(base_pose, tuple) else base_pose)
    rep = {"frames": n}
    PR = {}
    for it, m in props.items():
        pts = gp.model_points(m)
        PR[it] = (gp.prop_xf(it, pts.min(0), pts.max(0)), pts[::max(1, len(pts) // 500)],
                  ~gp.skin_skip_mask(body, gp.ITEMS[it]["socket"]))

    def prop_pts(g, it):
        xf, pts, _k = PR[it]
        G = g[body.names[gp.ITEMS[it]["socket"]]] @ xf
        return pts @ G[:3, :3].T + G[:3, 3]

    def glob(loc):
        return poses.globals_of(body, loc)

    # 1. limits ---------------------------------------------------------------------------------
    worst0 = {}
    changed = set()
    for bn in lim.J:
        i = body.names[bn]
        w_ = max(lim.excess(bn, gp._n(np.asarray(L[k][i][1], float))) for k in range(1, n))
        if w_ > 0.5:
            worst0[bn] = w_
            changed.add(bn)
            clamp_seq(lim, bn, i, L, range(1, n))
    for bn in changed:                       # eased over time, then back inside
        i = body.names[bn]
        Q = _gauss(_align([L[k][i][1] for k in range(n)]), 1.3, fixed=(0,))
        for k in range(1, n):
            L[k][i][1] = gp._n(Q[k])
        clamp_seq(lim, bn, i, L, range(1, n))
    rep["limits_clamped_deg"] = {k: round(v, 1) for k, v in sorted(worst0.items(), key=lambda x: -x[1])}

    # 2. right forearm/hand out of the body ----------------------------------------------------------
    arm_set = body.descendants("RightForeArm")
    hand_v = np.isin(body.dominant, list(arm_set))
    shoulder_set = body.descendants("RightShoulder") if "RightShoulder" in body.names else body.descendants("RightArm")
    hidden = set()
    for r_ in ("Scabbard", "SheathedHilt"):
        hidden |= body.descendants(r_)
    surf = ~np.isin(body.dominant, list(shoulder_set | hidden))
    hand_idx = np.where(hand_v)[0][::6]

    arm_mask = np.zeros(len(body.dominant), bool)
    arm_mask[hand_idx] = True

    def surface(g, excl):
        """The skin that does not move with the swung arm: (V, N, keep) for one frame."""
        V = body.skin(g)
        return V, gp.vertex_normals(V, body.tris), excl

    def arm_depth_on(S_):
        V, N, keep = S_
        return lambda g: gp.skin_depth(V, N, body.skin(g, mask=arm_mask), keep=keep, vote=6)[0]

    def search(k, bone, bad, ok_tol, max_deg=70, step=6):
        """The least swing (world axis * deg) of `bone` at frame k that makes bad() <= ok_tol
        and stays inside the limits; L untouched. None if none does."""
        g = glob(L[k])
        i = body.names[bone]
        q0 = gp._n(np.asarray(L[k][i][1], float))
        best = None
        for deg in range(step, max_deg + 1, step):
            for ax in AXES:
                q = _swing_local(body, g, L[k], bone, _rot(ax, deg))
                if lim.excess(bone, q) > 1.0:
                    continue
                L[k][i][1] = q
                if bad(glob(L[k])) <= ok_tol:
                    best = ax * deg
                    break
            if best is not None:
                break
        L[k][i][1] = q0
        return best

    def apply_swing(k, bone, v):
        i = body.names[bone]
        a_ = float(np.linalg.norm(v))
        if a_ > 1e-4:
            L[k][i][1] = _swing_local(body, glob(L[k]), L[k], bone, _rot(v / a_, a_))

    rep["right_arm_out"] = {}
    i_ra = body.names["RightArm"]
    for _round in range(2):
        Pv, need, bads = np.zeros((n, 3)), {}, {}
        for k in range(blend, n):
            arm_depth = arm_depth_on(surface(glob(L[k]), surf))
            d = arm_depth(glob(L[k]))
            if d > skin_tol:
                v = search(k, "RightArm", arm_depth, skin_tol * 0.6)
                rep["right_arm_out"][k] = [round(1000 * d, 1), None if v is None else round(float(np.linalg.norm(v)), 1)]
                if v is not None:
                    Pv[k], need[k] = v, float(np.linalg.norm(v))
                bads[k] = arm_depth
        if not need:
            break
        base = [list(L[k][i_ra]) for k in range(n)]
        sm = held_smooth(Pv, need, keep=range(blend))
        for k in range(blend, n):
            apply_swing(k, "RightArm", sm[k])
            if k in need and bads[k](glob(L[k])) > skin_tol:
                L[k][i_ra] = list(base[k])
                apply_swing(k, "RightArm", Pv[k])
        clamp_seq(lim, "RightArm", i_ra, L, range(blend, n))

    # 5a. floor for the body alone (so the shield is judged against where the body really lies)
    hips = body.names["Hips"]

    def lowest(g, with_props=True):
        m = float(body.skin(g)[:, 1].min())
        if with_props:
            for it in PR:
                m = min(m, float(prop_pts(g, it)[:, 1].min()))
        return m

    def put_floor(with_props, pin0):
        need = np.array([floor + 0.002 - lowest(glob(L[k]), with_props) for k in range(n)])
        if pin0:
            need[0] = 0.0
        dy = np.maximum(_gauss(need, 1.5, fixed=(0,) if pin0 else ()), need)
        if pin0:
            dy[0] = 0.0
        par = body.par[hips]
        for k in range(n):
            if abs(dy[k]) < 1e-6:
                continue
            gpar = glob(L[k])[par]
            dl = np.linalg.inv(gpar[:3, :3]) @ np.array([0.0, dy[k], 0.0])
            L[k][hips][0] = np.asarray(L[k][hips][0], float) + dl
        return dy

    dy1 = put_floor(False, False)

    # 3. the scutum above the ground (and out of the body): the shield arm swung at the shoulder and
    # the forearm turned about its own line (the board lies down flat), as little as clears; the
    # choices eased over the frames around
    rep["shield_up"] = {}
    if "scutum" in PR:
        l_arm = body.descendants("LeftShoulder") if "LeftShoulder" in body.names else body.descendants("LeftArm")
        keep_s = PR["scutum"][2] & ~np.isin(body.dominant, list(l_arm | hidden))
        ia, ifa = body.names["LeftArm"], body.names["LeftForeArm_d"]
        c_fa = lim.J["LeftForeArm_d"]["c"]
        swings = [np.zeros(3)] + [ax * d for d in range(10, 91, 10) for ax in AXES]
        twists = list(range(-90, 91, 15))

        def put_shield(k, p4, base):
            L[k][ia], L[k][ifa] = list(base[0]), list(base[1])
            apply_swing(k, "LeftArm", p4[:3])
            L[k][ifa][1] = gp._n(gp.q_mul(np.asarray(L[k][ifa][1], float), gp.q_axis(c_fa, math.radians(p4[3]))))

        def shield_ok(g):
            P = prop_pts(g, "scutum")
            low = float(P[:, 1].min())
            if low < floor + 0.001:
                return False, low
            V = body.skin(g)
            return gp.skin_depth(V, gp.vertex_normals(V, body.tris), P, keep=keep_s)[0] <= 0.012, low

        base = [(list(L[k][ia]), list(L[k][ifa])) for k in range(n)]
        Pv, need = np.zeros((n, 4)), {}
        prev = np.zeros(4)
        for k in range(blend, n):
            low0 = float(prop_pts(glob(L[k]), "scutum")[:, 1].min())
            if low0 >= floor + 0.003:
                prev = np.zeros(4)
                continue
            cands = []
            for sv in swings:
                for tw in twists:
                    p4 = np.array([sv[0], sv[1], sv[2], tw], float)
                    put_shield(k, p4, base[k])
                    if lim.excess("LeftArm", L[k][ia][1]) > 1.0 or lim.excess("LeftForeArm_d", L[k][ifa][1]) > 1.0:
                        continue
                    low = float(prop_pts(glob(L[k]), "scutum")[:, 1].min())
                    under = max(0.0, floor + 0.003 - low)
                    d = float(np.linalg.norm(sv))
                    cost = (1e5 * under * under + 60.0 * max(0.0, low - floor) + 0.12 * d + 0.06 * abs(tw)
                            + 0.04 * float(np.linalg.norm(sv - prev[:3])) + 0.03 * abs(tw - prev[3]))
                    cands.append((cost, p4))
            cands.sort(key=lambda c_: c_[0])
            pick = None
            for _c, p4 in cands[:12]:
                put_shield(k, p4, base[k])
                ok, low = shield_ok(glob(L[k]))
                if ok:
                    pick = (p4, low)
                    break
            put_shield(k, np.zeros(4), base[k])
            if pick is None:
                rep["shield_up"][k] = [round(1000 * (floor - low0), 1), None]
                continue
            Pv[k], need[k], prev = pick[0], float(np.linalg.norm(pick[0][:3])) + abs(pick[0][3]), pick[0]
            rep["shield_up"][k] = [round(1000 * (floor - low0), 1), round(float(np.linalg.norm(pick[0][:3])), 1),
                                   float(pick[0][3]), round(1000 * (pick[1] - floor), 1)]
            print("shield", k, rep["shield_up"][k], flush=True)
        failed = sorted(k for k, v in rep["shield_up"].items() if v[1] is None)
        rest = None
        tail = [k for k in failed if k >= n // 2]
        if tail:                               # lying still at the end: one resting place for the shield arm
            k_hold = tail[0]
            kr = n - 1
            diag = [gp._n(a_ + b_) for x_, a_ in enumerate(AXES[::2]) for b_ in AXES[2 * x_ + 2::2]]
            diag += [gp._n(a_ - b_) for x_, a_ in enumerate(AXES[::2]) for b_ in AXES[2 * x_ + 2::2]]
            J = lim.J["LeftForeArm_d"]
            hinge = gp._n(np.cross(J["n0"], J["f"]))
            best = None
            for sv in [np.zeros(3)] + [ax * d for d in range(15, 121, 15) for ax in AXES + diag]:
                for fl in (-40, -20, 0, 20, 40):
                    for tw in range(-90, 91, 15):
                        put_shield(kr, np.array([sv[0], sv[1], sv[2], tw], float), base[kr])
                        L[kr][ifa][1] = gp._n(gp.q_mul(gp.q_axis(hinge, math.radians(fl)), L[kr][ifa][1]))
                        if lim.excess("LeftArm", L[kr][ia][1]) > 1.0 or lim.excess("LeftForeArm_d", L[kr][ifa][1]) > 1.0:
                            continue
                        low = float(prop_pts(glob(L[kr]), "scutum")[:, 1].min())
                        if low < floor + 0.001:
                            continue
                        c_ = 60.0 * (low - floor) + 0.05 * float(np.linalg.norm(sv)) + 0.03 * abs(tw) + 0.03 * abs(fl)
                        if best is None or c_ < best[0]:
                            best = (c_, list(L[kr][ia]), list(L[kr][ifa]), low)
            put_shield(kr, np.zeros(4), base[kr])
            print("shield rest", k_hold, None if best is None else round(best[3] - floor, 3), flush=True)
            if best is not None:
                rest = (k_hold, best[1][1], best[2][1])
                rep["shield_rest"] = {"from_frame": k_hold, "low_mm": round(1000 * (best[3] - floor), 1)}
                for k in range(k_hold, n):
                    need.pop(k, None)
                    Pv[k] = 0.0
        if need:
            sm = held_smooth(Pv, need, keep=range(blend))
            for k in range(blend, n):
                put_shield(k, sm[k], base[k])
                if k in need and not shield_ok(glob(L[k]))[0]:
                    put_shield(k, Pv[k], base[k])
        if rest is not None:                   # eased into the resting place over 8 frames, then held
            k_hold, qa_r, qf_r = rest
            for k in range(max(blend, k_hold - 8), n):
                w = 1.0 if k >= k_hold else _smoothstep((k - (k_hold - 8)) / 8.0)
                L[k][ia][1] = _slerp(L[k][ia][1], qa_r, w)
                L[k][ifa][1] = _slerp(L[k][ifa][1], qf_r, w)
        clamp_seq(lim, "LeftArm", ia, L, range(blend, n))
        clamp_seq(lim, "LeftForeArm_d", ifa, L, range(blend, n))

    # 3b. what is left of a pop on the arms (one frame's fix next to another's): eased locally
    for bn in ("RightArm", "LeftArm", "LeftForeArm_d"):
        i = body.names[bn]
        for _r in range(4):
            Q = _align([L[k][i][1] for k in range(n)])
            jumps = [k for k in range(blend, n) if math.degrees(2 * math.acos(min(1.0, abs(float(Q[k] @ Q[k - 1]))))) > 35.0]
            if not jumps:
                break
            S_ = _gauss(Q, 1.5, fixed=tuple(range(blend)))
            for k in set(m for j_ in jumps for m in range(max(blend, j_ - 2), min(n, j_ + 2))):
                L[k][i][1] = gp._n(S_[k])
        clamp_seq(lim, bn, i, L, range(blend, n))

    # 4. the start on the base pose ------------------------------------------------------------------
    for k in range(0, min(blend, n)):
        w = _smoothstep(k / float(blend))
        for i in range(len(L[k])):
            a, b_ = P0[i], L[k][i]
            L[k][i] = [np.asarray(a[0], float) * (1 - w) + np.asarray(b_[0], float) * w,
                       _slerp(np.asarray(a[1], float), np.asarray(b_[1], float), w),
                       np.asarray(a[2], float) * (1 - w) + np.asarray(b_[2], float) * w]

    for bn in lim.J:                         # last word: nothing past the limits after the blend
        clamp_seq(lim, bn, body.names[bn], L, range(blend, n))

    # 4b. the shield once more against the floor where the later passes (rest pose held while the
    # body still rolls, de-pop, blend, clamps) put it under: the least extra swing at the shoulder
    # once down, the body lies on the ground (body alone; the props are then lifted off the ground
    # by their arms, not the body by its props)
    hy = [glob(L[k])[hips][1, 3] for k in range(n)]
    k_down = next((k for k in range(n) if hy[k] < 0.62), n)
    par = body.par[hips]
    for k in range(max(k_down, blend), n):
        d_ = floor + 0.002 - lowest(glob(L[k]), False)
        if abs(d_) > 0.002:
            gpar = glob(L[k])[par]
            L[k][hips][0] = np.asarray(L[k][hips][0], float) + np.linalg.inv(gpar[:3, :3]) @ np.array([0.0, d_, 0.0])
    for _outer in range(4):          # touch-ups and their de-pop, until the props stay off the ground
        for item_, arm_, top_ in (("scutum", "LeftArm", 60), ("gladius", "RightArm", 90), ("gladius", "RightForeArm", 60)):
            if item_ not in PR or arm_ not in lim.J:
                continue
            ia = body.names[arm_]
            extra = [ax * d for d in range(5, top_ + 1, 5) for ax in AXES]
            for _r in range(3):
                Pv, need = np.zeros((n, 3)), {}
                for k in range(blend, n):
                    if float(prop_pts(glob(L[k]), item_)[:, 1].min()) >= floor + 0.001:
                        continue
                    q0 = list(L[k][ia])
                    best_ = None
                    prev_ = Pv[k - 1] if k - 1 in need else np.zeros(3)
                    for sv in extra:
                        apply_swing(k, arm_, sv)
                        lo_ = float(prop_pts(glob(L[k]), item_)[:, 1].min())
                        ok = lim.excess(arm_, L[k][ia][1]) <= 1.0
                        L[k][ia] = list(q0)
                        if not ok:
                            continue
                        c_ = (float(np.linalg.norm(sv)) + 0.7 * float(np.linalg.norm(sv - prev_))
                              + 4000.0 * max(0.0, floor + 0.003 - lo_))
                        if best_ is None or c_ < best_[1]:
                            best_ = (sv, c_)
                    if best_ is not None:
                        Pv[k], need[k] = best_[0], float(np.linalg.norm(best_[0]))
                if not need:
                    break
                sm = held_smooth(Pv, need, keep=range(blend))
                q_keep = [list(L[k][ia]) for k in range(n)]
                for k in range(blend, n):
                    if np.linalg.norm(sm[k]) > 1e-6:
                        apply_swing(k, arm_, sm[k])
                        if k in need and float(prop_pts(glob(L[k]), item_)[:, 1].min()) < floor + 0.001:
                            L[k][ia] = list(q_keep[k])
                            apply_swing(k, arm_, Pv[k])
                clamp_seq(lim, arm_, ia, L, range(blend, n))
                rep.setdefault(item_ + "_touchup", []).append(len(need))

        for bn in ("RightArm", "RightForeArm", "LeftArm"):     # a touch-up's pop eased like 3b
            i = body.names[bn]
            for _r in range(4):
                Q = _align([L[k][i][1] for k in range(n)])
                jumps = [k for k in range(blend, n) if math.degrees(2 * math.acos(min(1.0, abs(float(Q[k] @ Q[k - 1]))))) > 30.0]
                if not jumps:
                    break
                S_ = _gauss(Q, 1.5, fixed=tuple(range(blend)))
                for k in set(m for j_ in jumps for m in range(max(blend, j_ - 2), min(n, j_ + 2))):
                    L[k][i][1] = gp._n(S_[k])
            clamp_seq(lim, bn, i, L, range(blend, n))

        if all(float(prop_pts(glob(L[k]), it_)[:, 1].min()) >= floor - 0.004 for k in range(blend, n) for it_ in ("scutum", "gladius") if it_ in PR):
            break

    # 5. the floor, props included; frame 0 pinned (it is the base pose, on the floor) -------------
    dy2 = put_floor(True, True)
    rep["hips_moved_mm"] = [round(1000 * float(min(dy1.min(), (dy1 + dy2).min())), 1),
                            round(1000 * float(max(dy1.max(), (dy1 + dy2).max())), 1)]
    rep["lowest_mm"] = round(1000 * (min(lowest(glob(L[k])) for k in range(n)) - floor), 1)

    # write ------------------------------------------------------------------------------------------
    j, b = gp.read_glb(clip_glb)
    an = j["animations"][0]
    for ch in an["channels"]:
        nm = j["nodes"][ch["target"]["node"]].get("name", "")
        path = ch["target"]["path"]
        i = body.names.get(nm)
        if i is None or path not in ("rotation", "translation"):
            continue
        s = an["samplers"][ch["sampler"]]
        cnt = j["accessors"][s["output"]]["count"]
        if cnt != n:
            if path == "rotation" and nm in {"RightArm", "LeftArm", "LeftForeArm_d"}:
                raise ValueError(f"{nm}: {cnt} keys, {n} frames")
            continue
        if path == "rotation":
            gp._write_accessor(j, b, s["output"], _align([L[k][i][1] for k in range(n)]))
        else:
            gp._write_accessor(j, b, s["output"], np.array([L[k][i][0] for k in range(n)], float))
    gp.write_glb(out_glb or clip_glb, j, b)
    return rep


def read_locals(clip_glb, body):
    clip = gp.Clip(clip_glb, body)
    return [body.locals_at(clip, k / gp.FPS) for k in range(clip.n_frames)]


def write_locals(clip_glb, body, L, bones, out_glb=None):
    """Rotation keys of `bones` (and the hips' translation, if listed) written back from L."""
    n = len(L)
    j, b = gp.read_glb(clip_glb)
    an = j["animations"][0]
    for ch in an["channels"]:
        nm = j["nodes"][ch["target"]["node"]].get("name", "")
        path = ch["target"]["path"]
        if nm not in bones or path not in ("rotation", "translation"):
            continue
        i = body.names[nm]
        s = an["samplers"][ch["sampler"]]
        if j["accessors"][s["output"]]["count"] != n:
            raise ValueError(f"{nm}: keys {j['accessors'][s['output']]['count']} != frames {n}")
        if path == "rotation":
            gp._write_accessor(j, b, s["output"], _align([L[k][i][1] for k in range(n)]))
        elif nm == "Hips":
            gp._write_accessor(j, b, s["output"], np.array([L[k][i][0] for k in range(n)], float))
    gp.write_glb(out_glb or clip_glb, j, b)


SIDE_OF = {"gladius": ("R", "RightArm"), "scutum": ("L", "LeftArm")}


def clear_props(clip_glb, body, props, keep=(), tol=0.012, max_deg=36, step=3, rounds=3, loop=False, out_glb=None):
    """Their After 0.44 items 1-2 on a finished clip: where a prop seated by the game's rule goes
    more than `tol` into the body's skin (the holding hand, forearm and scabbard left out, as the
    acceptance check does), the arm that holds it is swung at the shoulder, as little as clears,
    so the wrist moves away from the body and the hand keeps its turn on the forearm (no hand turn).
    Eased over the frames around; frames in `keep` (the shared guard's ends) stay exactly as they
    are. Returns {item: {frame: [mm before, deg]}, "after_mm": {item: worst}}."""
    lim = gp.Limits(body)
    L = read_locals(clip_glb, body)
    n = len(L)
    keep = set(keep)
    rep = {}
    PR = {}
    for it, m in props.items():
        pts = gp.model_points(m)
        PR[it] = (gp.prop_xf(it, pts.min(0), pts.max(0)), pts[::max(1, len(pts) // 600)],
                  ~gp.skin_skip_mask(body, gp.ITEMS[it]["socket"]))

    def glob(loc):
        return poses.globals_of(body, loc)

    def depth(g, it, V=None, N=None):
        xf, pts, kp = PR[it]
        G = g[body.names[gp.ITEMS[it]["socket"]]] @ xf
        P = pts @ G[:3, :3].T + G[:3, 3]
        if V is None:
            V = body.skin(g)
            N = gp.vertex_normals(V, body.tris)
        return gp.skin_depth(V, N, P, keep=kp)[0]

    touched = set()
    for it in PR:
        side, bone = SIDE_OF[it]
        i = body.names[bone]
        rep[it] = {}
        for _r in range(rounds):
            delta = np.zeros((n, 3))
            need = {}
            for k in range(n):
                if k in keep:
                    continue
                g = glob(L[k])
                d0 = depth(g, it)
                if d0 <= tol:
                    continue
                q0 = gp._n(np.asarray(L[k][i][1], float))
                e0 = lim.excess(bone, q0)
                best = None
                sh = g[i][:3, 3]
                wr = g[body.names[gp.ITEMS[it]["socket"]]][:3, 3]
                sp = g[body.names["Spine1"]][:3, 3]
                away = wr - sp
                away[1] = 0.0
                away = gp._n(away) if np.linalg.norm(away) > 1e-4 else np.array([-1.0 if side == "R" else 1.0, 0, 0])
                u = gp._n(wr - sh)
                axes = []
                for w_ in (away, gp._n(away + np.array([0, 0, 1.0])), np.array([0, 0, 1.0])):
                    a_ = np.cross(u, w_)
                    if np.linalg.norm(a_) > 1e-3:
                        axes.append(gp._n(a_))
                for deg in range(step, max_deg + 1, step):
                    for ax in axes:
                        ok = True
                        for dd_ in (0, step):          # clear at this swing and a little past it (the field is not smooth)
                            L[k][i][1] = _swing_local(body, g, L[k], bone, _rot(ax, deg + dd_))
                            if depth(glob(L[k]), it) > tol * 0.5:
                                ok = False
                                break
                        e = lim.excess(bone, _swing_local(body, g, L[k], bone, _rot(ax, deg)))
                        if ok and e <= e0 + 1.0:
                            c = deg + 2.0 * max(0.0, e - e0)
                            if best is None or c < best[0]:
                                best = (c, ax, deg)
                    if best is not None:
                        break
                L[k][i][1] = q0
                rep[it][k] = [round(1000 * d0, 1), None if best is None else best[2]]
                if best is not None:
                    delta[k] = best[1] * math.radians(best[2])
                    need[k] = math.radians(best[2])
            if not need:
                break
            touched.add(bone)
            # held over +-2 frames, then eased: the frames around swing with it
            held = np.zeros_like(delta)
            for k in range(n):
                ks = [m for m in range(max(0, k - 2), min(n, k + 3)) if m in need]
                if ks:
                    held[k] = delta[max(ks, key=lambda m: need[m])]
            sm = _gauss(held, 1.5, fixed=keep)
            for k in sorted(keep):
                sm[k] = 0.0
            for k in range(n):
                if k in keep:
                    continue
                v = sm[k]
                if k in need and np.linalg.norm(v) < need[k]:
                    v = delta[k]
                a = float(np.linalg.norm(v))
                if a < 1e-5:
                    continue
                g = glob(L[k])
                L[k][i][1] = _swing_local(body, g, L[k], bone, _rot(v / a, math.degrees(a)))
        rep.setdefault("after_mm", {})[it] = round(1000 * max(depth(glob(L[k]), it) for k in range(n)), 1)
    if touched:
        write_locals(clip_glb, body, L, touched, out_glb)
    return rep


def depop_glb(clip_glb, body, bones=None, keep=(), loop=False, limit_deg=None, sigma=1.5, rounds=6, out_glb=None):
    """What is left of a pop after the game-space passes (aim, props out of the skin, twist): a bone
    turning more than its limit in one frame is eased over the frames around (+-2), the frames in
    `keep` fixed, then put back inside the joint limits without wrap flips. limit_deg: {bone: deg}
    (default: wrists and forearms 26, the rest 40, under the check's 30/45). Returns a report."""
    lim = gp.Limits(body)
    L = read_locals(clip_glb, body)
    n = len(L)
    bones = bones or ["RightArm", "RightForeArm", "RightHand_d", "LeftArm", "LeftForeArm_d", "LeftHand_d"]
    keep = set(keep)
    rep = {}
    for bn in bones:
        if bn not in body.names:
            continue
        i = body.names[bn]
        th = (limit_deg or {}).get(bn, 26.0 if ("Hand" in bn or "ForeArm" in bn) else 40.0)
        before = None
        for _r in range(rounds):
            Q = _align([L[k][i][1] for k in range(n)])
            dj = [math.degrees(2 * math.acos(min(1.0, abs(float(Q[k] @ Q[k - 1]))))) for k in range(1, n)]
            if before is None:
                before = max(dj) if dj else 0.0
            jumps = [k + 1 for k, d in enumerate(dj) if d > th]
            if not jumps:
                break
            S_ = _gauss(Q, sigma, fixed=tuple(sorted(keep)))
            for k in set(m for j_ in jumps for m in range(max(0, j_ - 2), min(n, j_ + 2))):
                if k not in keep:
                    L[k][i][1] = gp._n(S_[k])
        if bn in lim.J and not any(lim.excess(bn, L[k][i][1]) > 1.0 for k in keep):
            clamp_seq(lim, bn, i, L, [k for k in range(n) if k not in keep])   # (a base pose over the
        Q = _align([L[k][i][1] for k in range(n)])
        after = max([math.degrees(2 * math.acos(min(1.0, abs(float(Q[k] @ Q[k - 1]))))) for k in range(1, n)] or [0.0])
        rep[bn] = [round(before or 0.0, 1), round(after, 1)]
    write_locals(clip_glb, body, L, set(bones), out_glb=out_glb)
    return rep


def hold_hand(clip_glb, body, side, frames, ref=0, rel="Hips", ease=3, out_glb=None):
    """0.45 (impact): the hand of `side` keeps over `frames` the place and turn it has on frame `ref`
    relative to bone `rel`: the shield stays where it was in front while the trunk recoils behind
    it. Done with small turns only (the upper arm swung at the shoulder toward the place, then the
    hand turned onto its turn), so the arm keeps its own elbow and twist; the first and last `ease`
    frames of the span blend from the clip. Returns a report."""
    from . import poses
    up_n, fa_n, wr_n, hd_n = poses.ARM[side]
    L = read_locals(clip_glb, body)

    def glob(loc):
        return poses.globals_of(body, loc)

    g_ref = glob(L[ref])
    Hr = np.asarray(g_ref[body.names[rel]], float)
    rel_w = np.linalg.inv(Hr) @ np.asarray(g_ref[body.names[wr_n]], float)
    frames = sorted(frames)
    rep = {}
    for k in frames:
        e = min(1.0, (k - frames[0] + 1) / float(ease + 1), (frames[-1] - k + 1) / float(ease + 1))
        w = 0.5 * (1 - math.cos(math.pi * e))
        for _it in range(3):
            g = glob(L[k])
            T = np.asarray(g[body.names[rel]], float) @ rel_w
            s = g[body.names[up_n]][:3, 3]
            cur = g[body.names[wr_n]][:3, 3]
            a, b_ = cur - s, (cur + w * (T[:3, 3] - cur)) - s
            L[k][body.names[up_n]][1] = _swing_local(body, g, L[k], up_n, gp.quat_mat(gp._arc(gp._n(a), gp._n(b_))))
        g = glob(L[k])
        Rc = gp._ortho(g[body.names[wr_n]][:3, :3])
        Rt = gp._ortho(T[:3, :3])
        qd = gp.mat_quat(Rt @ Rc.T)
        qd = qd if qd[3] >= 0 else -qd
        qd = gp._n(np.array([0.0, 0.0, 0.0, 1.0]) * (1 - w) + qd * w)
        L[k][body.names[wr_n]][1] = _swing_local(body, g, L[k], wr_n, gp.quat_mat(qd))
        g = glob(L[k])
        rep[k] = round(1000 * float(np.linalg.norm(g[body.names[wr_n]][:3, 3] - T[:3, 3])), 1)
    write_locals(clip_glb, body, L, {up_n, wr_n}, out_glb=out_glb)
    return {"wrist_off_mm": rep}


def clear_board(clip_glb, body, gladius_glb, scutum_glb, keep=(), gap=0.02, max_deg=45, step=3, rounds=3,
                out_glb=None):
    """0.45: the gladius off its own scutum. On a frame where the blade (tip to guard) or the sword
    forearm comes within `gap` of the board, or the blade lies in front of the board's face inside its
    outline (from the front: a blade through the shield), the sword arm is swung at the shoulder, as
    little as clears, so the wrist goes away from the board (out to the side and back); held over the
    frames around and eased, `keep` frames untouched. Returns {frame: [gap mm, over, deg]}, after."""
    lim = gp.Limits(body)
    L = read_locals(clip_glb, body)
    n = len(L)
    keep = set(keep)
    board = gp.Board(scutum_glb)
    sp_, gp_ = gp.model_points(scutum_glb), gp.model_points(gladius_glb)
    xs = gp.prop_xf("scutum", sp_.min(0), sp_.max(0))
    xg = gp.prop_xf("gladius", gp_.min(0), gp_.max(0))
    up_n, fa_n, wr_n, hd_n = poses.ARM["R"]
    i = body.names[up_n]

    def meas(g):
        Gs = g[body.names[gp.ITEMS["scutum"]["socket"]]] @ xs
        Gg = g[body.names[gp.ITEMS["gladius"]["socket"]]] @ xg
        tip = Gg[:3, 3]
        grd = Gg[:3, :3] @ np.array([0.0, 0.55, 0.0]) + Gg[:3, 3]
        bp = tip[None] + np.linspace(0, 1, 23)[:, None] * (grd - tip)[None]
        d = min(board.gap(Gs, tip, grd), board.gap(Gs, g[body.names[fa_n]][:3, 3], g[body.names[hd_n]][:3, 3]))
        return d, board.over(Gs, bp), Gs[:3, 3]

    def bad(g, slack=1.0):
        d, o, _c = meas(g)
        return d < gap * slack or o > 0

    rep = {}
    for _r in range(rounds):
        delta = np.zeros((n, 3))
        need = {}
        for k in range(n):
            if k in keep:
                continue
            g = poses.globals_of(body, L[k])
            d0, o0, cen = meas(g)
            if d0 >= gap and o0 == 0:
                continue
            q0 = gp._n(np.asarray(L[k][i][1], float))
            e0 = lim.excess(up_n, q0)
            sh = g[i][:3, 3]
            wr = g[body.names[wr_n]][:3, 3]
            away = wr - cen
            away[1] = 0.0
            away = gp._n(away) if np.linalg.norm(away) > 1e-4 else np.array([-1.0, 0, 0])
            u = gp._n(wr - sh)
            axes = []
            for w_ in (away, gp._n(away + np.array([-1.0, 0, 0])), np.array([-1.0, 0, 0]), np.array([0, 0, -1.0])):
                a_ = np.cross(u, w_)
                if np.linalg.norm(a_) > 1e-3:
                    axes.append(gp._n(a_))
            best = None
            for deg in range(step, max_deg + 1, step):
                for ax in axes:
                    ok = True
                    for dd_ in (0, step):
                        L[k][i][1] = _swing_local(body, g, L[k], up_n, _rot(ax, deg + dd_))
                        if bad(poses.globals_of(body, L[k]), 1.25):
                            ok = False
                            break
                    e = lim.excess(up_n, _swing_local(body, g, L[k], up_n, _rot(ax, deg)))
                    if ok:
                        c = deg + 2.0 * max(0.0, e - e0)
                        if best is None or c < best[0]:
                            best = (c, ax, deg)
                if best is not None:
                    break
            L[k][i][1] = q0
            rep[k] = [round(1000 * d0, 1), o0, None if best is None else best[2]]
            if best is not None:
                delta[k] = best[1] * math.radians(best[2])
                need[k] = math.radians(best[2])
        if not need:
            break
        held = np.zeros_like(delta)
        for k in range(n):
            ks = [m for m in range(max(0, k - 2), min(n, k + 3)) if m in need]
            if ks:
                held[k] = delta[max(ks, key=lambda m: need[m])]
        sm = _gauss(held, 1.5, fixed=keep)
        for k in range(n):
            if k in keep:
                continue
            v = sm[k]
            if k in need and np.linalg.norm(v) < need[k]:
                v = delta[k]
            a = float(np.linalg.norm(v))
            if a < 1e-5:
                continue
            g = poses.globals_of(body, L[k])
            L[k][i][1] = _swing_local(body, g, L[k], up_n, _rot(v / a, math.degrees(a)))
    after = [meas(poses.globals_of(body, L[k])) for k in range(n)]
    out = {"frames": rep, "after_gap_mm": round(1000 * min(a[0] for a in after), 1),
           "after_over": max(a[1] for a in after)}
    if rep:
        write_locals(clip_glb, body, L, {up_n}, out_glb)
    return out


def _accels(Q):
    """Per frame k (1..n-2): the angle between the turn k-1 -> k and the turn k -> k+1 (deg)."""
    out = np.zeros(len(Q))
    for k in range(1, len(Q) - 1):
        d0 = gp._n(gp.q_mul(Q[k], gp.q_inv(Q[k - 1])))
        d1 = gp._n(gp.q_mul(Q[k + 1], gp.q_inv(Q[k])))
        out[k] = math.degrees(2 * math.acos(min(1.0, abs(float(d0 @ d1)))))
    return out


def deaccel_locals(L, body, bones, thresh=12.0, keep=(), loop=False, rounds=10, sigma=1.2, limits=None):
    """0.55 (fix list 2, 5): the pops the game's lint counts, a joint whose speed changes suddenly
    (one frame's turn against the next's over `thresh` deg), eased: the frames round each such frame
    are pulled toward a Gaussian of their neighbours, a little more each round, the frames in `keep`
    fixed (a Gaussian of frames inside the joint table stays inside it, so no clamp after it).
    L: per-frame locals, changed in place. Returns {bone: [worst before, worst after]}."""
    lim = limits or gp.Limits(body)
    n = len(L)
    keep = set(keep)
    rep = {}
    for bn in bones:
        if bn not in body.names:
            continue
        i = body.names[bn]
        Q = _align([L[k][i][1] for k in range(n)])
        a0 = _accels(Q)
        before = float(a0.max()) if n > 2 else 0.0
        for _r in range(rounds):
            Q = _align([L[k][i][1] for k in range(n)])
            acc = _accels(Q)
            bad = [k for k in range(n) if acc[k] > thresh]
            if not bad:
                break
            S_ = _gauss(Q, sigma, fixed=tuple(sorted(keep)))
            for k in set(m for b_ in bad for m in range(max(1, b_ - 2), min(n - 1, b_ + 3))):
                if k not in keep:
                    L[k][i][1] = gp._n(0.5 * Q[k] + 0.5 * S_[k])
        Q = _align([L[k][i][1] for k in range(n)])
        rep[bn] = [round(before, 1), round(float(_accels(Q).max()) if n > 2 else 0.0, 1)]
    return rep


def deaccel_glb(clip_glb, body, bones, thresh=12.0, keep=(), out_glb=None, **kw):
    L = read_locals(clip_glb, body)
    rep = deaccel_locals(L, body, bones, thresh=thresh, keep=keep, **kw)
    write_locals(clip_glb, body, L, set(bones), out_glb=out_glb)
    return rep


def _ry_q(deg):
    a = math.radians(deg) / 2.0
    return np.array([0.0, math.sin(a), 0.0, math.cos(a)])


def _turn_one(loc, body, dlt, bones, split):
    for bn, w in zip(bones, split):
        i = body.names[bn]
        g = poses.globals_of(body, loc)
        Pq = gp.mat_quat(g[body.par[i]][:3, :3])
        Gq = gp.mat_quat(g[i][:3, :3])
        loc[i][1] = gp._n(gp.q_mul(gp.q_inv(Pq), gp.q_mul(_ry_q(dlt * w), Gq)))


def _split_excess(loc, body, dlt, bones, w, limits):
    t = [list(x) for x in loc]
    for i in (body.names[b] for b in bones):
        t[i] = [loc[i][0], np.array(loc[i][1], float), loc[i][2]]
    _turn_one(t, body, dlt, bones, (w, 1.0 - w))
    return sum(limits.excess(b, t[body.names[b]][1]) for b in bones if b in limits.J)


def turn_head_locals(L, body, deltas, bones=("Neck", "Head_d"), split=(0.5, 0.5), limits=None, keep=()):
    """0.55 (their spec 053): turn the head about the world up axis by deltas[k] deg on frame k, split
    between Neck and Head_d (half each, as their k34 stopgap), hips / chest / hands untouched. With
    limits: on a frame where the even split puts the Neck or Head_d over its limit, the share that
    is least over (eased over the frames around, frames in keep at half each)."""
    if limits is not None:
        n = len(L)
        dev = np.zeros(n)
        for k, dlt in enumerate(deltas):
            if abs(dlt) < 1e-6 or k in keep:
                continue
            e0 = _split_excess(L[k], body, dlt, bones, 0.5, limits)
            if e0 <= 0.0:
                continue
            best = min((_split_excess(L[k], body, dlt, bones, w, limits) + 0.01 * abs(w - 0.5), w)
                       for w in np.linspace(0.0, 1.0, 11))
            dev[k] = best[1] - 0.5
        if dev.any():
            ker = np.exp(-0.5 * (np.arange(-4, 5) / 1.5) ** 2)
            big = np.array([dev[max(0, k - 2):k + 3][np.argmax(np.abs(dev[max(0, k - 2):k + 3]))] for k in range(n)])
            sm = np.convolve(np.pad(big, 4, mode="edge"), ker / ker.sum(), mode="same")[4:-4]
            for k in keep:
                sm[k] = 0.0
        else:
            sm = dev
        for k, dlt in enumerate(deltas):
            if abs(dlt) >= 1e-6:
                w = 0.5 + float(sm[k])
                _turn_one(L[k], body, dlt, bones, (w, 1.0 - w))
        return L
    for k, dlt in enumerate(deltas):
        if abs(dlt) < 1e-6:
            continue
        for bn, w in zip(bones, split):
            i = body.names[bn]
            loc = L[k]
            g = [None] * len(loc)
            for n in body.order:
                m = gp.trs(*loc[n])
                g[n] = g[body.par[n]] @ m if n in body.par else m
            p = body.par[i]
            Pq = gp.mat_quat(g[p][:3, :3])
            Gq = gp.mat_quat(g[i][:3, :3])
            new_g = gp.q_mul(_ry_q(dlt * w), Gq)
            loc[i][1] = gp._n(gp.q_mul(gp.q_inv(Pq), new_g))
    return L


def head_forward_glb(clip_glb, body, target_deg=3.0, out_glb=None, mode="const"):
    """mode "const": one turn on every frame, frame 0 to target_deg (a loop stays closed)."""
    L = read_locals(clip_glb, body)
    g0 = body.globals(gp.Clip(clip_glb, body), 0.0)
    d = target_deg - gp.head_yaw_vs_chest(body, g0)
    turn_head_locals(L, body, [d] * len(L))
    write_locals(clip_glb, body, L, {"Neck", "Head_d"}, out_glb=out_glb)
    return round(d, 2)


# ---------------------------------------------------------------- 0.55: the head forward (their spec 053)
HEAD_TARGET_DEG = 3.0       # their k34: 32 -> 3 deg against the chest, half Neck, half Head_d
HEAD_TOL_DEG = 5.0          # their gate at the ends: within +-5 deg (the check fails over 8)
HEAD_STEADY = 0.8           # a march / run loop: this much of the head's swing off the line taken out


def _head_yaws(body, loc):
    g = poses.globals_of(body, loc)
    return gp.head_yaw_vs_chest(body, g), gp.bone_yaw_deg(body, g, gp.HEAD_BONE)


LOCO_POSES = ("combat_run_k", "march_carry", "pila_carry")


def is_loco(name):
    return bool(name) and (name in LOCO_POSES or str(name).endswith("_march"))


def head_turn_needed(body, loc, target=HEAD_TARGET_DEG, tol=HEAD_TOL_DEG, loco=False):
    """deg to turn the head so it looks forward: 0 if it already looks along the chest or along the
    line the man faces (world +Z, the culture guards' bladed stances and the march); else target
    minus its yaw against the chest, or for a run / march pose (loco) HEAD_STEADY of its turn off the
    line taken out, as the run loop's frame by frame."""
    vc, vw = _head_yaws(body, loc)
    if min(abs(vc), abs(vw)) <= tol:
        return 0.0
    return -HEAD_STEADY * vw if loco else target - vc


HEAD_BONES = ("Neck", "Head_d")


HEAD_SPLITS = (0.5, 0.65, 0.8)     # Neck's share of the turn: half, as their k34, unless that bends a
                                   # dropped (tired) head past its limit; then more on the neck


def _head_excess(loc, body, dlt, limits, w=0.5):
    t = loc
    if dlt:
        t = [list(x) for x in loc]
        for b in HEAD_BONES:
            i = body.names[b]
            t[i] = [loc[i][0], np.array(loc[i][1], float), loc[i][2]]
        _turn_one(t, body, dlt, HEAD_BONES, (w, 1.0 - w))
    return sum(limits.excess(b, t[body.names[b]][1]) for b in HEAD_BONES if b in limits.J)


def head_turn_share(loc, body, dlt, limits, w=0.5, slack=0.05, tol=0.95):
    """The share (0..1) of the turn the Neck / Head_d can take without going over their limits by
    more than the check lets pass (tol) or than they already were (a head bent to the limit turns
    less)."""
    if limits is None or not dlt:
        return 1.0
    e0 = max(_head_excess(loc, body, 0.0, limits) + slack, tol)
    if _head_excess(loc, body, dlt, limits, w) <= e0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(12):
        m = 0.5 * (lo + hi)
        if _head_excess(loc, body, dlt * m, limits, w) <= e0:
            lo = m
        else:
            hi = m
    return lo


def head_split(loc, body, dlt, limits):
    """(Neck's share, share of the turn taken) for a pose: the first split of HEAD_SPLITS that takes
    the whole turn, else the one that takes most."""
    best = (0.5, head_turn_share(loc, body, dlt, limits, 0.5))
    for w in HEAD_SPLITS[1:]:
        if best[1] >= 1.0:
            break
        sh = head_turn_share(loc, body, dlt, limits, w)
        if sh > best[1] + 1e-3:
            best = (w, sh)
    return best


def head_forward_pose(P, body, limits=None, **kw):
    loc = poses.locals_of(body, P)
    d = head_turn_needed(body, loc, loco=is_loco(P.get("name")), **kw)
    w, sh = head_split(loc, body, d, limits) if (d and limits is not None) else (0.5, 1.0)
    d *= sh
    if d:
        turn_head_locals([loc], body, [d], split=(w, 1.0 - w))
        P["bones"] = poses.from_locals(body, loc)
    return round(d, 2)


def head_forward_clip(clip_glb, body, out_glb=None, target=HEAD_TARGET_DEG, tol=HEAD_TOL_DEG, limits=None, scale=None):
    """Neck + Head_d only. A clip on a base pose: the turn its first / last frame needs, eased across
    the clip (the same on every frame when both ends need the same, so a loop stays closed; a death
    keeps its start's). A march or run loop without a base pose: the head held on the line the man
    faces (HEAD_STEADY of its swing off it taken out, frame by frame, the loop stays closed)."""
    clip = gp.Clip(clip_glb, body)
    ex = clip.extras or {}
    bp = ex.get("base_pose")
    loop = not ex.get("once")
    L = read_locals(clip_glb, body)
    n = len(L)
    if loop and (bp is None or (isinstance(bp, str) and is_loco(bp))):
        w = [_head_yaws(body, L[k])[1] for k in range(n)]
        if max(abs(x) for x in w) <= tol:
            return {"mode": "steady", "turn_deg": 0.0}
        d = [-HEAD_STEADY * x for x in w]
        mode = "steady"
    else:
        b_s = bp.get("start") if isinstance(bp, dict) else bp
        b_e = bp.get("end") if isinstance(bp, dict) else bp
        ds = head_turn_needed(body, L[0], target, tol, loco=is_loco(b_s)) if b_s else 0.0
        de = head_turn_needed(body, L[-1], target, tol, loco=is_loco(b_e)) if b_e else ds
        if b_e is None and b_s:
            de = ds
        if not b_s:
            ds = de
        if abs(ds) < 1e-6 and abs(de) < 1e-6:
            return {"mode": "ends", "turn_deg": [0.0, 0.0]}
        d = []
        for k in range(n):
            u = k / max(1, n - 1)
            u = u * u * (3 - 2 * u)
            d.append(ds + (de - ds) * u)
        mode = "ends"
    w = 0.5
    if limits is not None:         # the split of the base pose the turn is for (head_forward_pose)
        k_ref = 0 if abs(d[0]) > 1e-6 else n - 1
        w = head_split(L[k_ref], body, d[k_ref], limits)[0] if abs(d[k_ref]) > 1e-6 else 0.5
    if limits is not None:         # no further over the Neck / Head_d limits than before: the turn eased
        sh = np.array([head_turn_share(L[k], body, d[k], limits, w) for k in range(n)])   # off there
        if (sh < 1.0).any():
            lo = np.array([sh[max(0, k - 2):k + 3].min() for k in range(n)])
            ker = np.exp(-0.5 * (np.arange(-4, 5) / 1.5) ** 2)
            sm = np.convolve(np.pad(lo, 4, mode="edge"), ker / ker.sum(), mode="same")[4:-4]
            sm = np.minimum(sm, sh)
            sm[0], sm[-1] = sh[0], sh[-1]       # the ends as their base pose's (head_forward_pose)
            d = [x * float(c) for x, c in zip(d, sm)]
    if scale is not None:          # mid-clip, the turn eased off where it would put the face in a prop
        d = [x * float(sc) for x, sc in zip(d, scale)]
    turn_head_locals(L, body, d, split=(w, 1.0 - w))
    write_locals(clip_glb, body, L, {"Neck", "Head_d"}, out_glb=out_glb)
    return {"mode": mode, "turn_deg": [round(d[0], 2), round(d[-1], 2)] if mode == "ends"
            else round(max(abs(x) for x in d), 2), "eased_frames": [] if scale is None
            else [k for k, sc in enumerate(scale) if sc < 0.999]}
