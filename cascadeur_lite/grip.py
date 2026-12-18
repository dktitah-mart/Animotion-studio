"""0.36: take a prop in the hand and let it go (api.grab / api.release).

grab puts the prop's handle into the fist and keeps it there:
  - the handle: "auto" finds it on the mesh. A flat prop (a shield) is held by the bar behind
    the boss, on the side that faces the hand, along the shield's width; a sword by its grip (past
    the guard), a prop with no guard (a pilum) on its long axis where the hand already is.
    "cursor" takes the 3D cursor, "origin" the object's origin;
  - the fist: from the finger roots (index and pinky knuckles) - a bar sits under the curled
    fingers, about 0.8 of the way from the wrist to the knuckles and a little toward the palm,
    across the palm. A rig with no finger bones uses the hand bone's axes;
  - align=True also turns the prop about the handle point so the handle lies across the palm;
  - follow="hand": the prop rides the hand as it sits on the grab frame;
    follow="object": the prop's own motion is kept for the turn (a baked lagging shield, keys
    you made): the wrist turns on each frame so the hand holds the prop that way (at most
    wrist_limit degrees off the clip's own hand), then the prop rides the hand;
  - attach="parent" (whole clip): the prop is parented to an empty CL_grip_<prop> on the hand
    bone and its own transform keys are put aside (action kept with a fake user, release can
    bring it back). Exported to glTF the prop comes out as a child of the hand joint, which
    Godot imports as a BoneAttachment3D. attach="bake" (a frame range, e.g. a sword picked up
    mid-clip): the prop keeps being a free object and gets a key on every frame of the range.
release lets go: keep="motion" (default) keys the prop's world motion on every frame and
unparents it, keep="original" brings back the keys it had before grab, keep="frame" leaves it
where it is on the current frame with no keys.
"""
import math

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from . import mapping

_SIDE = {"L": ("Left", "_l", ".l", "_L", ".L"), "R": ("Right", "_r", ".r", "_R", ".R")}
TAG = "cl_grab"


def _arm(name):
    if name:
        ob = bpy.data.objects.get(name)
        if ob is None or ob.type != "ARMATURE":
            raise ValueError(f"no armature named {name!r}")
        return ob
    arms = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    if len(arms) == 1:
        return arms[0]
    raise ValueError("pass armature=<name>")


def _obj(o):
    ob = bpy.data.objects.get(o) if isinstance(o, str) else o
    if ob is None:
        raise ValueError(f"no object {o!r}")
    return ob


def hand_bone(arm, side="L", bone=None):
    if bone:
        if bone not in arm.pose.bones:
            raise ValueError(f"no bone {bone!r} on {arm.name}")
        return bone
    m = mapping.get_map(arm, bpy.data.texts)
    name = m.get("hand_" + side)
    if not name or name not in arm.pose.bones:
        raise ValueError(f"no hand_{side} bone found on {arm.name}: pass bone=")
    if name.endswith("_d") and name[:-2] in arm.data.bones:   # the game's socket bone (LeftHand)
        name = name[:-2]                                          # rides on the chain's LeftHand_d
    return name


def _finger(arm, fg, side):
    tags = _SIDE[side]
    for b in arm.data.bones:
        nm = b.name
        if fg.lower() in nm.lower() and nm.endswith("1") and any(t in nm for t in tags):
            return b.name
    return None


def _driver(arm, hand, side):
    """The bone that turns the wrist: the one the fingers hang from (LeftHand_d on the game
    rig, whose leaf LeftHand is the socket), else the hand itself."""
    i1 = _finger(arm, "Index", side)
    if i1:
        par = arm.data.bones[i1].parent
        b = arm.data.bones[hand]
        while b is not None and par is not None:
            if b.name == par.name:
                return par.name
            b = b.parent
    return hand


def _norm(M):
    """Location and rotation of a 4x4 (scale dropped)."""
    t, q, _ = M.decompose()
    return Matrix.LocRotScale(t, q, None)


def fist(arm, hand, side="L"):
    """Where a bar sits in the closed hand, in world space on the current frame: (point,
    3x3 with columns across the palm (index -> pinky), wrist -> knuckles, palm normal)."""
    W = arm.matrix_world
    pb = arm.pose.bones[hand]
    h = W @ pb.head
    i1, p1 = _finger(arm, "Index", side), _finger(arm, "Pinky", side)
    if i1 and p1:
        a = W @ arm.pose.bones[i1].head
        b = W @ arm.pose.bones[p1].head
        knuck = (a + b) * 0.5
        fwd = knuck - h
        L = fwd.length
        fwd.normalize()
        across = a - b
        across = (across - fwd * across.dot(fwd)).normalized()
        palm = fwd.cross(across).normalized()      # as hand_curl: toward the palm, left hand
        if side == "R":
            palm = -palm
        p = h + fwd * (0.8 * L) + palm * (0.28 * L)
    else:
        M = (W @ pb.matrix).to_3x3().normalized()
        across, fwd, palm = M.col[0], M.col[1], M.col[2]
        L = (W @ pb.tail - h).length
        p = h + fwd * (0.6 * L)
    R = Matrix((across, fwd, palm)).transposed()
    return p, R


def _hilt(co, l, lo, hi, n=36):
    """A sword's grip on its long axis l: the guard is a slice clearly wider than the blade
    in the outer third, the grip is the part past it (0.45 of the way to the end).
    None for a prop with no guard (a pilum, a spear: held where the hand is)."""
    L = hi - lo
    edges = np.linspace(lo, hi, n + 1)
    ax = [i for i in range(3) if i != l]
    w = np.zeros(n)
    for i in range(n):
        s = co[(co[:, l] >= edges[i]) & (co[:, l] <= edges[i + 1])]
        if len(s):
            w[i] = max(np.ptp(s[:, ax[0]]), np.ptp(s[:, ax[1]]))
    med = float(np.median(w[w > 0])) if np.any(w > 0) else 0.0
    if med <= 0:
        return None
    best = None
    for i in range(n):
        mid = 0.5 * (edges[i] + edges[i + 1])
        frac = (mid - lo) / L
        if w[i] > 1.4 * med and (frac < 0.35 or frac > 0.65):
            if best is None or w[i] > w[best]:
                best = i
    if best is None:
        return None
    gmid = 0.5 * (edges[best] + edges[best + 1])
    end = hi if gmid > lo + 0.5 * L else lo
    return float(gmid + 0.45 * (end - gmid))


def handle(ob, near=None, grip="auto"):
    """The handle point and its axis (world, or None) on the current frame."""
    Mw = ob.matrix_world
    if grip == "cursor":
        p = bpy.context.scene.cursor.location.copy()
        _, ax = handle(ob, p, "auto")
        return p, ax
    if grip == "origin" or ob.type != "MESH" or not len(ob.data.vertices):
        ax = None
        if ob.type == "MESH" and len(ob.data.vertices):
            _, ax = handle(ob, near, "auto")
        return Mw.translation.copy(), ax
    co = np.empty(len(ob.data.vertices) * 3)
    ob.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    lo, hi = co.min(0), co.max(0)
    size = hi - lo
    c = (lo + hi) * 0.5
    t, m, l = (int(i) for i in np.argsort(size))
    nl = np.array(Mw.inverted() @ near) if near is not None else c
    axis = np.zeros(3)
    g = c.copy()
    if size[t] < 0.4 * size[m]:                       # flat: a shield, the bar behind the boss
        rm, rl = max(0.05, 0.2 * size[m]), max(0.03, 0.06 * size[l])   # a bar has its vertices
        sel = co[(np.abs(co[:, m] - c[m]) < rm) & (np.abs(co[:, l] - c[l]) < rl)]   # at its ends
        if not len(sel):
            sel = co
        mid = 0.5 * (sel[:, t].min() + sel[:, t].max())   # the boss-to-bar middle: a curved board's
        back = 1.0 if nl[t] >= mid else -1.0            # bounding box centre sits behind it
        edge = sel[:, t].max() if back > 0 else sel[:, t].min()
        g[t] = edge - back * min(0.008, 0.25 * size[t])   # the middle of a ~16 mm bar
        axis[m] = 1.0                                  # the bar runs across the shield's width
    elif size[l] > 3.0 * size[m]:                     # long: a sword, a pilum
        hilt = _hilt(co, l, lo[l], hi[l])
        g[l] = hilt if hilt is not None else float(np.clip(nl[l], lo[l], hi[l]))
        axis[l] = 1.0
    else:
        return Mw.translation.copy(), None
    p = Mw @ Vector(g)
    ax = (Mw.to_3x3() @ Vector(axis)).normalized()
    return p, ax


def _seat(Mo, G, ax, P, R, align):
    """World correction that puts the handle point G on the fist P and, with align, the
    handle axis across the palm."""
    Rs = Matrix.Identity(4)
    if align and ax is not None:
        acr = R.col[0].copy()
        if ax.dot(acr) < 0:
            acr = -acr
        Rs = ax.rotation_difference(acr).to_matrix().to_4x4()
    return Matrix.Translation(P) @ Rs @ Matrix.Translation(-G) @ Mo


def _hand_world(arm, hand):
    return arm.matrix_world @ arm.pose.bones[hand].matrix


def _clamp(q, deg):
    q = q.normalized()
    if q.w < 0:
        q = -q
    ang = 2.0 * math.acos(min(1.0, q.w))
    lim = math.radians(deg)
    if ang <= lim or ang < 1e-9:
        return q, math.degrees(ang), False
    ax = Vector((q.x, q.y, q.z)).normalized()
    return Quaternion(ax, lim), math.degrees(ang), True


def _backup_action(ob, note):
    ad = ob.animation_data
    if ad is None or ad.action is None:
        return ""
    act = ad.action.copy()
    act.name = f"{ob.name}_{note}"
    act.use_fake_user = True
    return act.name


def _clear_transform_keys(ob):
    """Drop the object's location/rotation/scale F-curves (other keys stay)."""
    ad = ob.animation_data
    if ad is None or ad.action is None:
        return
    from .api import _bag
    act = ad.action.copy()
    act.name = ad.action.name + "_held"
    slot = ad.action_slot if hasattr(ad, "action_slot") else None
    ad.action = act
    if slot is not None and hasattr(ad, "action_slot"):
        try:
            ad.action_slot = act.slots[slot.identifier] if hasattr(act, "slots") else slot
        except (KeyError, TypeError, AttributeError):
            pass
    bag = _bag(ob)
    for fc in [fc for fc in bag.fcurves if fc.data_path in
               ("location", "rotation_quaternion", "rotation_euler", "rotation_axis_angle", "scale",
                "delta_location", "delta_rotation_euler", "delta_rotation_quaternion")]:
        bag.fcurves.remove(fc)
    if not len(bag.fcurves):
        ad.action = None


def grab(obj, armature=None, side="L", bone=None, grip="auto", follow="hand", frames=None,
         frame=None, curl=0.92, align=True, wrist_limit=45.0, attach=None, blend_in=0):
    """Put the prop's handle in the fist and keep it there (see the module text).
    blend_in=n (baked range only): over the first n frames the prop eases from its own
    motion into the fist, so a sword drawn from a scabbard doesn't jump into the hand.
    frames=(a, b) the hold (default the scene range); frame = the frame its seat is taken on
    (default the current frame if it is in the range, else a). curl = finger curl 0..1 (None
    leaves the fingers). Returns {"object", "bone", "socket", "attach", "follow",
    "grip_local", "fist_err_mm", "wrist_deg_max", "wrist_clamped"}."""
    sc = bpy.context.scene
    arm = _arm(armature)
    ob = _obj(obj)
    if ob == arm:
        raise ValueError("select the prop, not the armature")
    if ob.get(TAG):
        release(ob, keep="original")
    whole = frames is None
    a, b = (int(frames[0]), int(frames[1])) if frames else (sc.frame_start, sc.frame_end)
    attach = attach or ("parent" if whole else "bake")
    f0 = int(frame) if frame is not None else (sc.frame_current if a <= sc.frame_current <= b else a)
    hand = hand_bone(arm, side, bone)
    keep = sc.frame_current

    orig = {}
    for f in range(a, b + 1):
        sc.frame_set(f)
        orig[f] = ob.matrix_world.copy()
    sc.frame_set(f0)
    P, R = fist(arm, hand, side)
    G, ax = handle(ob, P, grip)
    Mseat = _seat(orig[f0], G, ax, P, R, align)
    corr = orig[f0].inverted() @ Mseat             # constant, in the prop's own axes
    H0 = _norm(_hand_world(arm, hand))
    rel = H0.inverted() @ _norm(Mseat)              # the prop in the hand's axes
    gl = H0.inverted() @ P                          # the fist point in the hand's axes

    wrist_max, clamped = 0.0, []
    if follow == "object":
        drv = _driver(arm, hand, side)
        pb = arm.pose.bones[drv]
        if pb.rotation_mode != "QUATERNION":
            pb.rotation_mode = "QUATERNION"
        Wi = arm.matrix_world.inverted()
        for f in range(a, b + 1):
            sc.frame_set(f)
            Ha = _hand_world(arm, hand)
            want = _norm(orig[f] @ corr) @ rel.inverted()
            D = want.to_quaternion() @ Ha.to_quaternion().inverted()
            D, ang, cl = _clamp(D, wrist_limit)
            wrist_max = max(wrist_max, ang)
            if cl:
                clamped.append(f)
            t, q, s = (arm.matrix_world @ pb.matrix).decompose()
            pb.matrix = Wi @ Matrix.LocRotScale(t, D @ q, s)
            pb.keyframe_insert("rotation_quaternion", frame=f, group=drv)
        sc.frame_set(f0)

    if curl is not None and curl > 0:
        from .api import hand_curl
        hand_curl(arm.name, float(curl), frames=(a, b), sides=side)

    info = {"armature": arm.name, "bone": hand, "side": side, "attach": attach,
            "frames": [a, b]}
    sock_name = ""
    if attach == "parent":
        info["backup"] = _backup_action(ob, "before_grab")
        _clear_transform_keys(ob)
        sc.frame_set(f0)
        sock_name = "CL_grip_" + ob.name
        sock = bpy.data.objects.get(sock_name)
        if sock is None:
            sock = bpy.data.objects.new(sock_name, None)
            sock.empty_display_type = "ARROWS"
            sock.empty_display_size = 0.08
            (ob.users_collection[0] if ob.users_collection else sc.collection).objects.link(sock)
        sock.parent = arm
        sock.parent_type = "BONE"
        sock.parent_bone = hand
        sock.matrix_parent_inverse.identity()
        bl = arm.data.bones[hand].length
        Hp = _hand_world(arm, hand) @ Matrix.Translation((0.0, bl, 0.0))   # bone parents sit on the tail
        Sw = Matrix.LocRotScale(P, H0.to_quaternion(), None)              # socket: on the fist, hand's axes
        sock.matrix_basis = Hp.inverted() @ Sw
        ob.parent = sock
        ob.parent_type = "OBJECT"
        ob.matrix_parent_inverse.identity()
        _, _, s0 = orig[f0].decompose()
        ob.matrix_basis = Sw.inverted() @ Matrix.LocRotScale(*_norm(Mseat).decompose()[:2], s0)
        info["socket"] = sock.name
    else:
        info["backup"] = _backup_action(ob, "before_grab")
        if ob.rotation_mode != "QUATERNION":
            ob.rotation_mode = "QUATERNION"
        for f in range(a, b + 1):
            sc.frame_set(f)
            Hw = _norm(_hand_world(arm, hand))
            _, _, s = orig[f].decompose()
            t, q, _ = (Hw @ rel).decompose()
            n = int(blend_in or 0)
            if n > 0 and f < a + n:
                w = (f - a) / float(n)
                w = w * w * (3.0 - 2.0 * w)
                to, qo, _ = orig[f].decompose()
                t, q = to.lerp(t, w), qo.slerp(q, w)
            M = Matrix.LocRotScale(t, q, s)
            if ob.parent:
                M = (ob.parent.matrix_world @ ob.matrix_parent_inverse).inverted() @ M
            ob.matrix_basis = M
            ob.keyframe_insert("location", frame=f)
            ob.keyframe_insert("rotation_quaternion", frame=f)
    ob[TAG] = info

    # how well it holds: the handle against the fist on every frame
    err = 0.0
    Gl = (_norm(Mseat)).inverted() @ P              # handle point in the prop's axes
    a_chk = a + int(blend_in or 0) if attach != "parent" else a
    for f in range(min(a_chk, b), b + 1):
        sc.frame_set(f)
        Pf, _ = fist(arm, hand, side)
        Gf = _norm(ob.matrix_world) @ Gl
        err = max(err, (Gf - Pf).length)
    sc.frame_set(keep)
    rq = rel.to_quaternion()
    return {"object": ob.name, "bone": hand, "socket": sock_name, "attach": attach, "follow": follow,
            "frames": [a, b],
            "grip_local": {"p": [round(v, 5) for v in gl], "q_prop": [round(v, 6) for v in rq],
                           "prop_origin": [round(v, 5) for v in rel.translation]},
            "fist_err_mm": round(err * 1000.0, 3), "wrist_deg_max": round(wrist_max, 2),
            "wrist_clamped": clamped}


def release(obj, keep="motion", frames=None):
    """Let the prop go (see the module text). Returns {"object", "keep", "frames"}."""
    sc = bpy.context.scene
    ob = _obj(obj)
    info = ob.get(TAG)
    if not info:
        raise ValueError(f"{ob.name} is not held (grab it first)")
    info = info.to_dict() if hasattr(info, "to_dict") else dict(info)
    a, b = (int(frames[0]), int(frames[1])) if frames else (sc.frame_start, sc.frame_end)
    cur = sc.frame_current
    mats = {}
    if keep == "motion":
        for f in range(a, b + 1):
            sc.frame_set(f)
            mats[f] = ob.matrix_world.copy()
    sc.frame_set(cur)
    Mcur = ob.matrix_world.copy()
    sock = bpy.data.objects.get(info.get("socket", "")) if info.get("socket") else None
    if sock is not None and ob.parent == sock:
        ob.parent = None
        ob.matrix_world = Mcur
    if keep == "original":
        bk = bpy.data.actions.get(info.get("backup", ""))
        if bk is not None:
            if ob.animation_data is None:
                ob.animation_data_create()
            ob.animation_data.action = bk
            if hasattr(ob.animation_data, "action_slot") and hasattr(bk, "slots") and len(bk.slots):
                ob.animation_data.action_slot = bk.slots[0]
        else:
            ob.matrix_world = Mcur
    elif keep == "motion":
        if ob.rotation_mode != "QUATERNION":
            ob.rotation_mode = "QUATERNION"
        for f in range(a, b + 1):
            M = mats[f]
            if ob.parent:
                M = (ob.parent.matrix_world @ ob.matrix_parent_inverse).inverted() @ M
            ob.matrix_basis = M
            ob.keyframe_insert("location", frame=f)
            ob.keyframe_insert("rotation_quaternion", frame=f)
            ob.keyframe_insert("scale", frame=f)
    else:
        ob.matrix_world = Mcur
    if sock is not None and not sock.children:
        bpy.data.objects.remove(sock, do_unlink=True)
    del ob[TAG]
    sc.frame_set(cur)
    return {"object": ob.name, "keep": keep, "frames": [a, b]}
