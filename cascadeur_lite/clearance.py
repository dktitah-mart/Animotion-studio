"""0.42: self-clearance and the file's lane, and the hidden body under the cloth.

solve(): on every frame the fighter's own parts are kept off his own shield and body, and his
elbows and weapon inside the file's lane, with the arms only (two-bone IK of the hands and the
elbow's plane turned about the shoulder-wrist line); the legs are never touched, so the feet
keep their contacts.
  - forearm_L / elbow_L / thigh_L (and hand_L when it is not the shield hand) against the inner
    face of the own shield (own_shield_margin);
  - hand_R and the weapon against the own shield and against the body's capsules (torso, head,
    thighs; self_body_margin);
  - elbows and the weapon inside |x| <= lane_width_m / 2 across the fighter (armature X).
A thigh that runs into the shield moves the shield (the shield hand), not the leg.

tuck_under_cloth(): the body's vertices that the cloth covers in the rest pose go in toward the
axis of their bone (shrink, with a soft edge `falloff_m` where the skin shows), so a deep step
does not push skin through the cloth. Only positions change: the vertex count, their order, UVs
and weights stay as they are (VAT-safe, scripts/vat_bake.gd).
"""
import math

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from . import grip, mapping

DEF_R = {"torso": 0.13, "neck": 0.06, "head": 0.10, "thigh_L": 0.075, "thigh_R": 0.075,
         "upper_arm_L": 0.045, "upper_arm_R": 0.045, "forearm_L": 0.038, "forearm_R": 0.038}
TOL = 0.0005            # a clip under half a millimetre is not reported


def _armobj(a):
    return a if isinstance(a, bpy.types.Object) else grip._arm(a)


def _smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def _seg_dist(p, a, b):
    """(distance, closest point) of p to the segment a-b."""
    ab = b - a
    t = 0.0 if ab.length_squared < 1e-12 else max(0.0, min(1.0, (p - a).dot(ab) / ab.length_squared))
    c = a + ab * t
    return (p - c).length, c


def _body_meshes(arm):
    return [o for o in bpy.data.objects if o.type == "MESH" and o.parent == arm
            and any(md.type == "ARMATURE" for md in o.modifiers)]


def _chain(arm, top, bottom):
    """Bone names from `top` up the parents to `bottom`, both included."""
    out = []
    b = arm.data.bones.get(top)
    while b is not None:
        out.append(b.name)
        if b.name == bottom:
            break
        b = b.parent
    return out


def _dominant(ob):
    """Index of the vertex group with the largest weight on each vertex (-1: none)."""
    dom = np.full(len(ob.data.vertices), -1, dtype=np.int64)
    for v in ob.data.vertices:
        best, bw = -1, 0.0
        for g in v.groups:
            if g.weight > bw:
                best, bw = g.group, g.weight
        dom[v.index] = best
    return dom


class Body:
    """The fighter's parts on the current frame: segments, radii, hands, props."""

    def __init__(self, arm, shield=None, weapon=None):
        self.arm = arm
        self.m = mapping.get_map(arm, bpy.data.texts)
        self.shield = shield
        self.weapon = weapon
        self.radius = dict(DEF_R)
        self._radii()
        self.shield_side = None
        if shield is not None and shield.get(grip.TAG):
            self.shield_side = shield[grip.TAG].get("side")
        self.weapon_side = "R"
        if weapon is not None and weapon.get(grip.TAG):
            self.weapon_side = weapon[grip.TAG].get("side") or "R"
        if shield is not None:
            me = shield.data
            co = [v.co.copy() for v in me.vertices]
            self.s_bvh = BVHTree.FromPolygons(co, [tuple(p.vertices) for p in me.polygons])
        if weapon is not None:
            co = np.empty(len(weapon.data.vertices) * 3)
            weapon.data.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3)
            ax = int(np.argmax(np.ptp(co, axis=0)))
            pick = list(np.argsort(co[:, ax])[[0, -1]])            # both ends first
            rng = np.random.default_rng(7)
            if len(co) > 160:
                pick += list(rng.choice(len(co), 158, replace=False))
            else:
                pick += list(range(len(co)))
            self.w_local = [Vector(co[i]) for i in pick]

    # -- parts
    def _bone(self, key):
        n = self.m.get(key)
        return self.arm.pose.bones.get(n) if n else None

    def _radii(self):
        """Each capsule's radius from the body mesh in the rest pose: the 30th percentile of
        its vertices' distance to the bone line (the defaults where there is no mesh)."""
        arm, m = self.arm, self.m
        W = arm.matrix_world
        segs = self.rest_segments()
        for ob in _body_meshes(arm):
            dom = _dominant(ob)
            names = [g.name for g in ob.vertex_groups]
            co = np.empty(len(ob.data.vertices) * 3)
            ob.data.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3) @ np.array(ob.matrix_world.to_3x3()).T + np.array(ob.matrix_world.translation)
            for key, (a, b, bones) in segs.items():
                gi = [i for i, n in enumerate(names) if n in bones]
                sel = np.isin(dom, gi)
                if sel.sum() < 30:
                    continue
                P = co[sel]
                A, B = np.array(a), np.array(b)
                ab = B - A
                t = np.clip(((P - A) @ ab) / max(ab @ ab, 1e-12), 0.0, 1.0)
                d = np.linalg.norm(P - (A + np.outer(t, ab)), axis=1)
                self.radius[key] = float(np.clip(np.percentile(d, 30), 0.6 * DEF_R[key], 1.15 * DEF_R[key]))
            break

    def rest_segments(self):
        arm, m = self.arm, self.m
        W = arm.matrix_world
        bb = arm.data.bones

        def hd(k):
            b = bb.get(m.get(k) or "")
            return (W @ b.head_local) if b else None

        out = {}
        if hd("hips") and hd("chest"):
            out["torso"] = (hd("hips"), hd("neck") or hd("chest"), _chain(arm, m["chest"], m["hips"]))
        for s in "LR":
            if hd("thigh_" + s) and hd("shin_" + s):
                out["thigh_" + s] = (hd("thigh_" + s), hd("shin_" + s), [m["thigh_" + s]])
            if hd("upper_arm_" + s) and hd("forearm_" + s):
                out["upper_arm_" + s] = (hd("upper_arm_" + s), hd("forearm_" + s), [m["upper_arm_" + s]])
            if hd("forearm_" + s) and hd("hand_" + s):
                out["forearm_" + s] = (hd("forearm_" + s), hd("hand_" + s), [m["forearm_" + s]])
        return {k: v for k, v in out.items() if k in DEF_R}

    def pt(self, key, tail=False):
        pb = self._bone(key)
        if pb is None:
            return None
        return self.arm.matrix_world @ (pb.tail if tail else pb.head)

    def capsules(self):
        """Body capsules a weapon or the other hand must keep off: (name, a, b, r)."""
        out = []
        hips, chest, neck, head = self.pt("hips"), self.pt("chest"), self.pt("neck"), self.pt("head")
        if hips and (neck or chest):
            out.append(("torso", hips, neck or chest, self.radius["torso"]))
        if head:
            top = self.pt("head", tail=True)
            out.append(("head", head + (top - head) * 0.3 if top else head, top or head, self.radius["head"]))
        for s in "LR":
            a, b = self.pt("thigh_" + s), self.pt("shin_" + s)
            if a and b:
                out.append(("thigh_" + s, a, b, self.radius["thigh_" + s]))
        return out

    def lane_x(self, p):
        """Across the file: the armature's X, from the hips."""
        Wi = self.arm.matrix_world.inverted()
        return (Wi @ p).x - (Wi @ self.pt("hips")).x

    def weapon_pts(self):
        if self.weapon is None:
            return []
        Mw = self.weapon.matrix_world
        return [Mw @ c for c in self.w_local]

    def shield_hit(self, p, r):
        """Depth (m) by which a ball of radius r at p is on or past the shield's inner face, and
        the world direction toward the body side; (0, None) when it is clear or off the shield."""
        if self.shield is None:
            return 0.0, None
        Mw = self.shield.matrix_world
        Mi = Mw.inverted()
        pl = Mi @ p
        q, n, _, dist = self.s_bvh.find_nearest(pl)
        if q is None:
            return 0.0, None
        ref = Mi @ (self.pt("chest") or self.pt("hips"))
        if n.dot(ref - q) < 0.0:
            n = -n
        v = pl - q
        s = v.dot(n)
        if (v - n * s).length > 0.012:           # beside the rim, not over the face
            return 0.0, None
        nw = (Mw.to_3x3() @ n).normalized()
        sc = Mw.to_3x3().to_scale()
        return max(0.0, (r - s * sc.x)), nw

    def hand(self, side):
        hb = grip.hand_bone(self.arm, side)
        return grip.fist(self.arm, hb, side)[0]


def frame_clips(B, f, own_shield_margin=0.015, self_body_margin=0.02, lane_width_m=0.78):
    """Every clip on the current frame: dicts {frame, part, against, depth_mm, push: world
    vector that clears it, mover: "R"|"L" (the hand to move) or "elbow_L"/"elbow_R"}."""
    out = []
    rad = B.radius

    def add(part, against, depth, push, mover):
        if depth > TOL:
            out.append({"frame": f, "part": part, "against": against, "depth_mm": round(depth * 1000, 2),
                        "push": push, "mover": mover})

    # own shield
    if B.shield is not None:
        mg = own_shield_margin
        ss = B.shield_side or "L"
        for s in ("L",) if ss == "L" else ("R",):
            el, wr = B.pt("forearm_" + s), B.pt("hand_" + s)
            if el is not None and wr is not None:
                for part, p in (("elbow_" + s, el), ("forearm_" + s, el.lerp(wr, 0.4))):
                    d, n = B.shield_hit(p, rad["forearm_" + s] + mg)
                    add(part, "shield", d, n * d if n else None, "elbow_" + s)
        for s in "LR":
            a, b = B.pt("thigh_" + s), B.pt("shin_" + s)
            if a is None or b is None:
                continue
            for t in (0.5, 0.8, 1.0):
                d, n = B.shield_hit(a.lerp(b, t), rad["thigh_" + s] + mg)
                if n is not None and s == "L":
                    add("thigh_" + s, "shield", d, -n * d, ss)
                elif n is not None:
                    add("thigh_" + s, "shield", d, -n * d, ss)
        other = "R" if ss == "L" else "L"
        if B.shield_side is None:
            d, n = B.shield_hit(B.hand(ss), 0.035 + mg)
            add("hand_" + ss, "shield", d, n * d if n else None, ss)
        d, n = B.shield_hit(B.hand(other), 0.035 + mg)
        add("hand_" + other, "shield", d, n * d if n else None, other)
        best = (0.0, None)
        for p in B.weapon_pts():
            d, n = B.shield_hit(p, mg)
            if d > best[0]:
                best = (d, n)
        add("weapon", "shield", best[0], best[1] * best[0] if best[1] else None, B.weapon_side)

    # own body
    mg = self_body_margin
    ws = B.weapon_side
    caps = B.capsules()
    pts = [("hand_" + ws, B.hand(ws), 0.03)] + [("weapon", p, 0.0) for p in B.weapon_pts()]
    for cname, a, b, r in caps:
        best = (0.0, None, None)
        for part, p, pr in pts:
            dist, c = _seg_dist(p, a, b)
            d = r + pr + mg - dist
            if d > best[0]:
                out_dir = (p - c).normalized() if dist > 1e-6 else Vector((0, 0, 1))
                best = (d, out_dir, part)
        if best[1] is not None:
            add(best[2], cname, best[0], best[1] * best[0], ws)

    # the lane
    if lane_width_m:
        half = 0.5 * lane_width_m
        X = (B.arm.matrix_world.to_3x3() @ Vector((1, 0, 0))).normalized()
        for s in "LR":
            el = B.pt("forearm_" + s)
            if el is None:
                continue
            x = B.lane_x(el)
            d = abs(x) + rad["upper_arm_" + s] - half
            add("elbow_" + s, "lane", d, -X * math.copysign(d, x), "elbow_" + s)
        best = (0.0, 0.0)
        for part, p, pr in pts:
            x = B.lane_x(p)
            d = abs(x) + pr - half
            if d > best[0]:
                best = (d, x)
        add("weapon", "lane", best[0], -X * math.copysign(best[0], best[1]), ws)
    return out


def _elbow_cost(B, side, E, Wr, own_shield_margin, self_body_margin, lane_width_m):
    """How far an elbow at E (wrist at Wr) is from clear: shield, torso, lane."""
    c = 0.0
    rf = B.radius["forearm_" + side]
    if B.shield is not None and (B.shield_side or "L") == side:
        for p in (E, E.lerp(Wr, 0.4)):
            c += B.shield_hit(p, rf + own_shield_margin)[0]
    for cname, a, b, r in B.capsules():
        if cname in ("torso", "head"):
            dist, _ = _seg_dist(E, a, b)
            c += max(0.0, r + rf + 0.005 - dist)
    if lane_width_m:
        c += max(0.0, abs(B.lane_x(E)) + B.radius["upper_arm_" + side] - 0.5 * lane_width_m)
    return c


_TWIST_SIGN = {}


def _turn_elbow(B, side, f, theta, Hh):
    """Turn the arm's bend plane by theta about the shoulder-wrist line, the hand kept where
    Hh (its world matrix) puts it; keys the arm on f."""
    from . import solver
    ctx = bpy.context
    up, lo, end, hand = grip._arm_chain(B.arm, side)
    W = B.arm.matrix_world
    tgt = W @ end.head
    sg = _TWIST_SIGN.get(B.arm.name + side, 1.0)
    solver.two_bone_ik(ctx, B.arm, up, lo, end, tgt, 1.0, twist=sg * theta, reach_soft=0.0, bend_min=0.0)
    ctx.view_layer.update()
    return grip.place_hand(B.arm, side, Hh, f)


def _fix_elbow(B, side, f, kw):
    """Search the bend plane's turn (smallest first) that clears the elbow; apply it."""
    up, lo, end, hand = grip._arm_chain(B.arm, side)
    W = B.arm.matrix_world
    S, E, Wr = W @ up.head, W @ lo.head, W @ end.head
    ax = (Wr - S).normalized()
    c0 = _elbow_cost(B, side, E, Wr, **kw)
    if c0 <= TOL:
        return 0.0
    best = (c0, 0.0)
    for k in range(1, 61):
        for th in (math.radians(3 * k), -math.radians(3 * k)):
            Er = S + Quaternion(ax, th) @ (E - S)
            c = _elbow_cost(B, side, Er, Wr, **kw)
            if c < best[0] - 1e-6:
                best = (c, th)
        if best[0] <= TOL:
            break
    th = best[1]
    if th == 0.0:
        return 0.0
    Hh = grip._norm(W @ hand.matrix)
    key = B.arm.name + side
    if key not in _TWIST_SIGN:
        b0 = [(pb, pb.matrix_basis.copy()) for pb in (up, lo, end, hand)]
        _turn_elbow(B, side, None, th, Hh)
        E1 = W @ lo.head
        want = S + Quaternion(ax, th) @ (E - S)
        alt = S + Quaternion(ax, -th) @ (E - S)
        _TWIST_SIGN[key] = 1.0 if (E1 - want).length <= (E1 - alt).length else -1.0
        for pb, mb in b0:
            pb.matrix_basis = mb
        bpy.context.view_layer.update()
    _turn_elbow(B, side, f, th, Hh)
    return th


def _move_hand(B, side, d, f):
    hb = grip.hand_bone(B.arm, side)
    Hw = grip._norm(grip._hand_world(B.arm, hb))
    if d.length > 0.12:
        d = d.normalized() * 0.12
    return grip.place_hand(B.arm, side, Matrix.Translation(d) @ Hw, f)


def _search_hand(B, f, cl, kw):
    """When the pushes fight (in the lane but out of the shield, say): try small moves of each
    mover hand in 26 directions and keep the one that leaves the least clip depth."""
    arm = B.arm
    W3 = arm.matrix_world.to_3x3()
    dirs = []
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for k in (-1, 0, 1):
                if i or j or k:
                    dirs.append((W3 @ Vector((i, j, k))).normalized())
    cost = lambda L: sum(c["depth_mm"] for c in L)
    sides = sorted({c["mover"][-1] for c in cl if c["mover"][-1] in "LR"})
    for s in sides:
        hb = grip.hand_bone(arm, s)
        H0 = grip._norm(grip._hand_world(arm, hb))
        best = (cost(cl), None)
        for r in (0.02, 0.04, 0.07, 0.1, 0.14):
            for d in dirs:
                grip.place_hand(arm, s, Matrix.Translation(d * r) @ H0, None)
                bpy.context.view_layer.update()
                c = cost(frame_clips(B, f, **kw)) + 0.01 * r * 1000
                if c < best[0] - 1e-6:
                    best = (c, d * r)
            if best[1] is not None and best[0] < 0.01 * r * 1000 + TOL * 1000:
                break
        grip.place_hand(arm, s, (Matrix.Translation(best[1]) if best[1] is not None else Matrix()) @ H0, f)
        bpy.context.view_layer.update()
        cl = frame_clips(B, f, **kw)
        if not cl:
            break
    return cl


def _auto_props(arm):
    sh = wp = None
    for o in bpy.data.objects:
        info = o.get(grip.TAG)
        if not info:
            continue
        sk = bpy.data.objects.get(info.get("socket") or "")
        if sk is not None and sk.parent != arm and o.parent is not None and o.parent.parent != arm:
            continue
        dims = sorted(o.dimensions)
        if dims[1] > 0.3 and sh is None:          # broad: a shield
            sh = o
        elif wp is None:
            wp = o
    return sh, wp


def solve(armature, frames=None, shield=None, weapon=None, own_shield_margin=0.015,
          self_body_margin=0.02, lane_width_m=0.78, iters=5, feather=3, fix=True):
    """See the module. Returns {"frames", "clips_before", "fixed_frames", "max_hand_shift_mm",
    "elbow_turn_deg_max", "radii", "self_clips": [clips left]}."""
    sc = bpy.context.scene
    arm = _armobj(armature)
    shield = grip._obj(shield) if shield else None
    weapon = grip._obj(weapon) if weapon else None
    if shield is None and weapon is None:
        shield, weapon = _auto_props(arm)
    a, b = (int(frames[0]), int(frames[1])) if frames else (sc.frame_start, sc.frame_end)
    B = Body(arm, shield, weapon)
    kw = {"own_shield_margin": own_shield_margin, "self_body_margin": self_body_margin,
          "lane_width_m": lane_width_m}
    hb = {s: grip.hand_bone(arm, s) for s in "LR"}
    before, left, done = [], [], {}
    shift_max, turn_max = 0.0, 0.0
    for f in range(a, b + 1):
        sc.frame_set(f)
        cl = frame_clips(B, f, **kw)
        before += cl
        if not cl or not fix:
            continue
        H0 = {s: grip._hand_world(arm, hb[s]).translation.copy() for s in "LR"}
        th_sum = {"L": 0.0, "R": 0.0}
        for _ in range(iters):
            moves = {"L": Vector(), "R": Vector()}
            elbows = set()
            per = {}
            for c in cl:
                if c["mover"].startswith("elbow_"):
                    elbows.add(c["mover"][-1])
                elif c["push"] is not None:
                    k = (c["mover"], c["against"])
                    if k not in per or c["push"].length > per[k].length:
                        per[k] = c["push"]
            for (s, _), v in per.items():
                moves[s] += v * 1.05
            for s in "LR":
                if moves[s].length > TOL:
                    _move_hand(B, s, moves[s], f)
            bpy.context.view_layer.update()
            for s in sorted(elbows):
                th_sum[s] += _fix_elbow(B, s, f, kw)
            bpy.context.view_layer.update()
            cl = frame_clips(B, f, **kw)
            if not cl:
                break
        if cl:
            cl = _search_hand(B, f, cl, kw)
        left += cl
        dl = {s: grip._hand_world(arm, hb[s]).translation - H0[s] for s in "LR"}
        done[f] = (dl, th_sum)
        shift_max = max(shift_max, max(v.length for v in dl.values()))
        turn_max = max(turn_max, max(abs(t) for t in th_sum.values()))
    # ease in and out of the fixed frames (a part of the nearest fix)
    if fix and done and feather > 0:
        fixed = sorted(done)
        for g in range(a, b + 1):
            if g in done:
                continue
            f = min(fixed, key=lambda x: abs(x - g))
            if abs(f - g) > feather:
                continue
            w = _smooth(1.0 - abs(f - g) / float(feather + 1))
            dl, th = done[f]
            sc.frame_set(g)
            for s in "LR":
                if abs(th[s]) > 1e-4:
                    hand = arm.pose.bones[hb[s]]
                    _turn_elbow(B, s, g, th[s] * w, grip._norm(arm.matrix_world @ hand.matrix))
                if dl[s].length > TOL:
                    _move_hand(B, s, dl[s] * w, g)
            bpy.context.view_layer.update()
            left += frame_clips(B, g, **kw)
    strip = lambda L: [{k: v for k, v in c.items() if k not in ("push",)} for c in L]
    return {"frames": [a, b], "clips_before": len(before), "clips_before_list": strip(before)[:50],
            "fixed_frames": len(done), "max_hand_shift_mm": round(shift_max * 1000, 2),
            "elbow_turn_deg_max": round(math.degrees(turn_max), 2),
            "radii": {k: round(v, 4) for k, v in B.radius.items()},
            "self_clips": strip(left)}


def check(armature, frames=None, shield=None, weapon=None, **kw):
    """The clips only (nothing is changed): a list of {frame, part, against, depth_mm}."""
    return solve(armature, frames, shield, weapon, fix=False, **kw)["clips_before_list"]


# ---------------------------------------------------------------------------------------------
# tuck_under_cloth

def mesh_pieces(ob):
    """The loose pieces of a mesh: [{"indices", "count", "z": [min, max] (object space)}],
    largest first (to pick a tunic or a skirt that lives in the body's mesh)."""
    me = ob.data
    n = len(me.vertices)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e in me.edges:
        a, b = find(e.vertices[0]), find(e.vertices[1])
        if a != b:
            parent[a] = b
    co = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    # seams split by the exporter: the same position is the same piece
    key = {}
    for i, c in enumerate(np.round(co, 4)):
        k = tuple(c)
        if k in key:
            a, b = find(i), find(key[k])
            if a != b:
                parent[a] = b
        else:
            key[k] = i
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    out = []
    for idx in groups.values():
        z = co[idx, 2]
        out.append({"indices": idx, "count": len(idx), "z": [float(z.min()), float(z.max())],
                    "x": [float(co[idx, 0].min()), float(co[idx, 0].max())]})
    out.sort(key=lambda d: -d["count"])
    return out


def _cloth_tris(spec):
    """(object, set of vertex indices or None) of one cloth entry."""
    if isinstance(spec, dict):
        ob = grip._obj(spec["object"])
        idx = spec.get("indices")
        if idx is None and spec.get("vertex_group"):
            g = ob.vertex_groups[spec["vertex_group"]].index
            idx = [v.index for v in ob.data.vertices if any(x.group == g and x.weight > 0.5 for x in v.groups)]
        return ob, set(idx) if idx is not None else None
    return grip._obj(spec), None


def tuck_under_cloth(body_mesh, cloth_meshes, shrink=0.55, margin_m=0.012, falloff_m=0.04,
                     armature=None, only=None, reach_m=0.45, outside_tol_m=0.02):
    """See the module. cloth_meshes: objects (the whole mesh is cloth) or {"object", "indices"}
    / {"object", "vertex_group"} when the cloth lives in the body's own mesh (those vertices
    are never moved). only: the vertex indices that may move (default all but the cloth).
    A vertex already outside the cloth by more than outside_tol_m in the rest pose is gear
    over the cloth (a scabbard, a belt), not skin under it: it stays.
    Returns {"vertices", "covered", "moved", "max_shift_mm", "same_count"}."""
    ob = grip._obj(body_mesh)
    me = ob.data
    arm = _armobj(armature) if armature else (ob.parent if ob.parent and ob.parent.type == "ARMATURE" else
                                                next((md.object for md in ob.modifiers if md.type == "ARMATURE"), None))
    n = len(me.vertices)
    Mw = ob.matrix_world
    co = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    W3, Wt = np.array(Mw.to_3x3()), np.array(Mw.translation)
    cw = co @ W3.T + Wt
    # the cloth's surface (world, rest pose) and the vertices that are cloth
    tris, verts, skip = [], [], np.zeros(n, dtype=bool)
    for spec in cloth_meshes:
        cob, idx = _cloth_tris(spec)
        cme = cob.data
        base = len(verts)
        cM = cob.matrix_world
        verts += [cM @ v.co for v in cme.vertices]
        for p in cme.polygons:
            vs = list(p.vertices)
            if idx is not None and not all(v in idx for v in vs):
                continue
            tris.append(tuple(base + v for v in vs))
        if cob == ob:
            sel = list(idx) if idx is not None else range(n)
            skip[list(sel)] = True
    if only is not None:
        allow = np.zeros(n, dtype=bool)
        allow[list(only)] = True
        skip_move = ~allow
    else:
        skip_move = np.zeros(n, dtype=bool)
    bvh = BVHTree.FromPolygons(verts, tris)
    # each vertex's bone line (its heaviest group), rest pose
    dom = _dominant(ob)
    names = [g.name for g in ob.vertex_groups]
    seg = {}
    if arm is not None:
        Wa = arm.matrix_world
        for gi, nm in enumerate(names):
            bn = arm.data.bones.get(nm)
            if bn is not None:
                seg[gi] = (Wa @ bn.head_local, Wa @ bn.tail_local)
    covered = np.zeros(n, dtype=bool)
    radial = np.zeros((n, 3))
    centre = np.zeros((n, 3))
    room = np.full(n, np.inf)
    for i in range(n):
        if skip[i] or dom[i] not in seg:
            continue
        p = Vector(cw[i])
        _, c = _seg_dist(p, *seg[dom[i]])
        r = p - c
        if r.length < 1e-5:
            continue
        u = r.normalized()
        hit = bvh.ray_cast(p, u, reach_m)
        if hit[0] is not None:
            covered[i], room[i] = True, hit[3]
        else:
            back = bvh.ray_cast(p, -u, min(r.length, outside_tol_m))   # just outside the cloth
            if back[0] is not None:
                covered[i], room[i] = True, -back[3]
        radial[i] = r
        centre[i] = c
    # the soft edge: the distance to the nearest skin that shows
    open_i = np.where(~covered & ~skip & ~skip_move)[0]
    kd = KDTree(len(open_i))
    for j, i in enumerate(open_i):
        kd.insert(cw[i], j)
    kd.balance()
    new = cw.copy()
    moved, smax = 0, 0.0
    for i in np.where(covered & ~skip_move)[0]:
        _, _, dist = kd.find(cw[i]) if len(open_i) else (None, None, 1e9)
        w = _smooth(dist / max(falloff_m, 1e-6))
        if w <= 1e-4:
            continue
        r = np.linalg.norm(radial[i])
        go = max(shrink * r, margin_m - room[i]) * w
        go = min(go, 0.95 * r)
        new[i] = centre[i] + radial[i] * ((r - go) / r)
        moved += 1
        smax = max(smax, go)
    # back to object space, positions only
    Wi = np.linalg.inv(W3)
    loc = (new - Wt) @ Wi.T
    d = loc - co
    me.vertices.foreach_set("co", loc.ravel())
    if me.shape_keys:
        for kb in me.shape_keys.key_blocks:
            kc = np.empty(n * 3)
            kb.data.foreach_get("co", kc)
            kb.data.foreach_set("co", (kc.reshape(-1, 3) + d).ravel())
    me.update()
    return {"vertices": len(me.vertices), "covered": int(covered.sum()), "moved": moved,
            "max_shift_mm": round(smax * 1000, 1), "same_count": len(me.vertices) == n}
