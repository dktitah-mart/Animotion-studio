"""Light control rig: 6 points (hips, chest, 2 hands, 2 feet) with IK/FK.

Hips and chest stay FK bones. Each limb gets a control empty for the
hand/foot and a pole empty for the elbow/knee, an IK constraint on the
lower bone and a Copy Rotation on the end bone. The armature property
"cl_ik_<limb>" (0 = FK, 1 = IK) drives both constraints.

v0.5: Build keys the controls and poles on every frame of the scene range from
the FK animation (so turning IK on keeps the motion), and Bake writes FK with
the exact analytic two-bone IK toward the controls instead of reading
Blender's IK constraint, whose knee lands a few cm off and depends on the
previous frame.

v0.6: no IK constraint any more. A handler poses the limbs with the same analytic
two-bone IK that Bake uses, from the FK keys, on every frame change and every
control move, so the viewport shows exactly what Bake writes. Spread Edit moves a
control's neighbouring keys with a smooth falloff instead of a one-frame jerk.
"""
import math

import bpy
from bpy.app.handlers import persistent
from mathutils import Matrix, Quaternion, Vector

from .mapping import LIMBS

PREFIX = "CL_ctrl_"


def _empty(name, display="CUBE", size=0.08):
    ob = bpy.data.objects.get(name)
    if ob is None:
        ob = bpy.data.objects.new(name, None)
        bpy.context.scene.collection.objects.link(ob)
    ob.empty_display_type = display
    ob.empty_display_size = size
    return ob


def _pole_pos(arm, upper, lower, end, dist=0.4, prev_dir=None):
    """A point in front of the knee/elbow, in the plane of the limb. When the limb is
    straight it has no plane: keep the previous frame's direction."""
    W = arm.matrix_world
    H, K, A = W @ upper.head, W @ lower.head, W @ end.head
    u = (A - H).normalized() if (A - H).length > 1e-6 else Vector((0, 0, -1))
    d = (K - H) - u * (K - H).dot(u)
    if d.length < 0.01 * max((K - H).length, 1e-6):
        d = prev_dir if prev_dir is not None else (W.to_3x3() @ Vector((0, -1, 0)))
    d = d - u * d.dot(u)
    return K + d.normalized() * dist, d.normalized()


def _key_empty(ob, f):
    ob.keyframe_insert("location", frame=f)
    ob.keyframe_insert("rotation_quaternion", frame=f)


def _key_controls(context, arm, m, frames):
    """Key every control and pole on every frame from the FK animation (before the
    constraints exist, so FK is what is read)."""
    pbs = arm.pose.bones
    W = arm.matrix_world
    limbs = [(l, r) for l, r in LIMBS.items() if all(x in m for x in r)]
    objs = {}
    for limb, _ in limbs:
        ctrl = _empty(PREFIX + limb, "CUBE", 0.07)
        pole = _empty(PREFIX + limb + "_pole", "SPHERE", 0.05)
        for ob in (ctrl, pole):
            ob.rotation_mode = "QUATERNION"
            ob.animation_data_clear()
        objs[limb] = (ctrl, pole)
    prev = {}
    for f in frames:
        context.scene.frame_set(f)
        for limb, roles in limbs:
            upper, lower, end = (pbs[m[r]] for r in roles)
            ctrl, pole = objs[limb]
            ctrl.matrix_world = W @ end.matrix
            pos, prev[limb] = _pole_pos(arm, upper, lower, end, prev_dir=prev.get(limb))
            pole.matrix_world = Matrix.Translation(pos)
            _key_empty(ctrl, f)
            _key_empty(pole, f)
    return objs


def build(context, arm, m, key_frames=None):
    """key_frames: frames to key the controls on (default: the scene range).
    An empty list keys nothing (a static pose)."""
    pbs = arm.pose.bones
    sc = context.scene
    keep = sc.frame_current
    arm["cl_rig"] = 0                       # read the FK pose, not the old rig
    for limb, roles in LIMBS.items():
        for pb in (pbs[m[r]] for r in roles if r in m):
            for c in [c for c in pb.constraints if c.name.startswith("CL ")]:
                pb.constraints.remove(c)
    context.view_layer.update()
    if key_frames is None:
        key_frames = range(sc.frame_start, sc.frame_end + 1)
    if len(key_frames):
        _key_controls(context, arm, m, key_frames)
    sc.frame_set(keep)
    made = []
    for limb, roles in LIMBS.items():
        if not all(r in m for r in roles):
            continue
        upper, lower, end = (pbs[m[r]] for r in roles)
        W = arm.matrix_world
        ctrl = _empty(PREFIX + limb, "CUBE", 0.07)
        pole = _empty(PREFIX + limb + "_pole", "SPHERE", 0.05)
        if not len(key_frames):
            ctrl.matrix_world = W @ end.matrix
            pole.matrix_world = Matrix.Translation(_pole_pos(arm, upper, lower, end)[0])
        for pb in (upper, lower, end):      # the live IK starts every frame from FK keys
            _ensure_fk_key(arm, pb, keep)
        arm["cl_ik_" + limb] = 1.0
        made.append(limb)
    arm["cl_rig"] = 1
    _MAPS[arm.name] = m
    _last.pop(arm.name, None)
    context.view_layer.update()
    apply_live(context, arm, m)
    return made


# ------------------------------------------------------------------ live IK

_MAPS = {}
_busy = [False]
_last = {}


def _rot_path(pb):
    return "rotation_quaternion" if pb.rotation_mode == "QUATERNION" else (
        "rotation_axis_angle" if pb.rotation_mode == "AXIS_ANGLE" else "rotation_euler")


def _bone_fcurves(arm):
    from .animio import _fcurves
    ad = arm.animation_data
    out = {}
    if not ad or not ad.action:
        return out
    for fc in _fcurves(ad):
        dp = fc.data_path
        if dp.startswith('pose.bones["'):
            out.setdefault(dp.split('"')[1], []).append(fc)
    return out


def _ensure_fk_key(arm, pb, frame):
    fcs = _bone_fcurves(arm).get(pb.name, [])
    if not any(fc.data_path.endswith(_rot_path(pb)) for fc in fcs):
        pb.keyframe_insert(_rot_path(pb), frame=frame, group=pb.name)


def _fk_reset(arm, bones, frame, fcs=None):
    """Put the limb back on its FK keys at this frame (the live IK and edits made on top
    of it are not keyed, so they would otherwise pile up)."""
    fcs = _bone_fcurves(arm) if fcs is None else fcs
    for pb in bones:
        for fc in fcs.get(pb.name, []):
            prop = fc.data_path.rsplit(".", 1)[1]
            if prop in ("rotation_quaternion", "rotation_euler", "location", "scale"):
                getattr(pb, prop)[fc.array_index] = fc.evaluate(frame)


def _solve_limb(context, arm, bones, limb, w):
    """Analytic IK toward the control and pole, blended with FK by w. Used by the
    viewport and by Bake, so both give the same pose."""
    from .solver import two_bone_ik
    W = arm.matrix_world
    upper, lower, end = bones
    ctrl = bpy.data.objects[PREFIX + limb].matrix_world
    pole = bpy.data.objects[PREFIX + limb + "_pole"].matrix_world.translation
    fk_rot = (W @ end.matrix).to_quaternion()
    two_bone_ik(context, arm, upper, lower, end, ctrl.translation.copy(), w, pole=pole.copy())
    q = fk_rot.slerp(ctrl.to_quaternion(), w)
    Mw = W @ end.matrix
    end.matrix = W.inverted() @ Matrix.LocRotScale(Mw.translation, q, Mw.to_scale())
    context.view_layer.update()


def _live_limbs(arm, m):
    return [l for l in LIMBS if ("cl_ik_" + l) in arm.keys() and all(r in m for r in LIMBS[l])
            and bpy.data.objects.get(PREFIX + l) and bpy.data.objects.get(PREFIX + l + "_pole")]


def apply_live(context, arm, m=None):
    """Pose the rig's limbs for the current frame: FK keys, then IK toward the controls."""
    if not arm.get("cl_rig"):
        return
    m = m or _MAPS.get(arm.name)
    if m is None:
        from . import mapping
        m = _MAPS[arm.name] = mapping.get_map(arm, bpy.data.texts)
    f = context.scene.frame_current
    limbs = _live_limbs(arm, m)
    fcs = _bone_fcurves(arm)
    was = _busy[0]
    _busy[0] = True
    try:
        for limb in limbs:
            _fk_reset(arm, _limb(arm, m, limb), f, fcs)
        context.view_layer.update()
        for limb in limbs:
            w = float(arm.get("cl_ik_" + limb, 0.0))
            if w > 0.0:
                _solve_limb(context, arm, _limb(arm, m, limb), limb, w)
        _last[arm.name] = _signature(context, arm, limbs)
    finally:
        _busy[0] = was


def _signature(context, arm, limbs):
    sig = [context.scene.frame_current]
    for limb in limbs:
        sig.append(round(float(arm.get("cl_ik_" + limb, 0.0)), 5))
        for suffix in ("", "_pole"):
            M = bpy.data.objects[PREFIX + limb + suffix].matrix_world
            sig += [round(x, 6) for row in M for x in row]
    return tuple(sig)


def _rig_arms(scene):
    return [ob for ob in scene.objects if ob.type == "ARMATURE" and ob.get("cl_rig")]


@persistent
def _on_frame(scene, depsgraph=None):
    if _busy[0]:
        return
    for arm in _rig_arms(scene):
        apply_live(bpy.context, arm)


@persistent
def _on_update(scene, depsgraph=None):
    if _busy[0]:
        return
    for arm in _rig_arms(scene):
        m = _MAPS.get(arm.name)
        if m is None:
            apply_live(bpy.context, arm)
            continue
        if _signature(bpy.context, arm, _live_limbs(arm, m)) != _last.get(arm.name):
            apply_live(bpy.context, arm, m)


def register_handlers():
    for lst, fn in ((bpy.app.handlers.frame_change_post, _on_frame),
                    (bpy.app.handlers.depsgraph_update_post, _on_update)):
        for h in [h for h in lst if getattr(h, "__name__", "") == fn.__name__]:
            lst.remove(h)
        lst.append(fn)


def unregister_handlers():
    for lst, fn in ((bpy.app.handlers.frame_change_post, _on_frame),
                    (bpy.app.handlers.depsgraph_update_post, _on_update)):
        for h in [h for h in lst if getattr(h, "__name__", "") == fn.__name__]:
            lst.remove(h)


# ------------------------------------------------------------------ editing

def _falloff(d, r):
    return 0.5 * (1.0 + math.cos(math.pi * min(abs(d), r + 1) / (r + 1)))


def _ob_fcurves(ob):
    from .animio import _fcurves
    ad = ob.animation_data
    return list(_fcurves(ad)) if ad and ad.action else []


def spread_edit(context, ob, radius=6, frame=None):
    """A control moved on one frame: move its keys on the `radius` frames around with a
    smooth (cosine) falloff, so the edit blends in instead of jerking for one frame.
    The edit is the control's current transform minus its keys at this frame; if it is
    already keyed there, minus what its neighbours give at this frame."""
    sc = context.scene
    f = sc.frame_current if frame is None else frame
    fcs = _ob_fcurves(ob)
    if not fcs:
        return 0
    ob.rotation_mode = "QUATERNION"

    def at(t, exclude=None):
        loc = Vector(ob.location)
        rot = Quaternion(ob.rotation_quaternion)
        for fc in fcs:
            if exclude is not None:
                kp = [k for k in fc.keyframe_points if abs(k.co[0] - exclude) > 0.5]
                ks = sorted(kp, key=lambda k: k.co[0])
                lo = [k for k in ks if k.co[0] < exclude]
                hi = [k for k in ks if k.co[0] > exclude]
                if lo and hi:
                    a, b = lo[-1], hi[0]
                    v = a.co[1] + (b.co[1] - a.co[1]) * (t - a.co[0]) / (b.co[0] - a.co[0])
                else:
                    v = (lo or hi or [None])[-1].co[1] if (lo or hi) else fc.evaluate(t)
            else:
                v = fc.evaluate(t)
            if fc.data_path == "location":
                loc[fc.array_index] = v
            elif fc.data_path == "rotation_quaternion":
                rot[fc.array_index] = v
        return loc, rot.normalized()

    cur_loc, cur_rot = Vector(ob.location), Quaternion(ob.rotation_quaternion).normalized()
    k_loc, k_rot = at(f)
    if (cur_loc - k_loc).length < 1e-7 and cur_rot.rotation_difference(k_rot).angle < 1e-6:
        k_loc, k_rot = at(f, exclude=f)           # already keyed: compare with the neighbours
    d_loc = cur_loc - k_loc
    d_rot = k_rot.rotation_difference(cur_rot)
    frames = sorted({int(round(k.co[0])) for fc in fcs for k in fc.keyframe_points
                     if abs(k.co[0] - f) <= radius} | {f})
    new = {}
    for t in frames:
        w = _falloff(t - f, radius)
        if t == f:
            base_l, base_r = k_loc, k_rot
        else:
            base_l, base_r = at(t)
        new[t] = (base_l + d_loc * w, Quaternion().slerp(d_rot, w) @ base_r)
    was = _busy[0]
    _busy[0] = True
    try:
        for t, (l, r) in new.items():
            ob.location = l
            ob.rotation_quaternion = r
            ob.keyframe_insert("location", frame=t)
            ob.keyframe_insert("rotation_quaternion", frame=t)
        ob.location, ob.rotation_quaternion = new[f]
    finally:
        _busy[0] = was
    context.view_layer.update()
    return len(new)


def _limb(arm, m, limb):
    pbs = arm.pose.bones
    return tuple(pbs[m[r]] for r in LIMBS[limb])


def snap_fk_to_ik(context, arm, m, limb, key=False):
    """Copy what IK shows into the FK bones, then switch the limb to FK."""
    bones = _limb(arm, m, limb)
    apply_live(context, arm, m)
    mats = [pb.matrix.copy() for pb in bones]
    was = _busy[0]
    _busy[0] = True
    try:
        arm["cl_ik_" + limb] = 0.0
        for pb, M in zip(bones, mats):
            pb.matrix = M
            context.view_layer.update()
            if key:
                pb.keyframe_insert(_rot_path(pb), group=pb.name)
    finally:
        _busy[0] = was
    if key:
        apply_live(context, arm, m)


def snap_ik_to_fk(context, arm, m, limb):
    """Move the control and pole to the FK pose, then switch to IK."""
    upper, lower, end = bones = _limb(arm, m, limb)
    was = _busy[0]
    _busy[0] = True
    try:
        arm["cl_ik_" + limb] = 0.0
        _fk_reset(arm, bones, context.scene.frame_current)
        context.view_layer.update()
        W = arm.matrix_world
        ctrl = bpy.data.objects[PREFIX + limb]
        pole = bpy.data.objects[PREFIX + limb + "_pole"]
        ctrl.matrix_world = W @ end.matrix
        pole.matrix_world = Matrix.Translation(_pole_pos(arm, upper, lower, end)[0])
        for ob in (ctrl, pole):
            if ob.animation_data and ob.animation_data.action:
                _key_empty(ob, context.scene.frame_current)
        arm["cl_ik_" + limb] = 1.0
        context.view_layer.update()
    finally:
        _busy[0] = was
    apply_live(context, arm, m)


def bake_to_fk(context, arm, m, frame_start, frame_end):
    """Bake the IK limbs into FK keys and remove the rig. Each frame is solved with the
    exact analytic IK toward the control and its pole (blended by the limb's IK value),
    the same solve the viewport shows."""
    from .solver import _key_bone
    pbs = arm.pose.bones
    limbs = [l for l in LIMBS if bpy.data.objects.get(PREFIX + l) and
             all(r in m for r in LIMBS[l])]
    for limb in limbs:                        # rigs from 0.5 and older: IK constraints
        for pb in _limb(arm, m, limb):
            for c in [c for c in pb.constraints if c.name.startswith("CL ")]:
                c.mute = True
    baked = set()
    was = _busy[0]
    _busy[0] = True
    try:
        for f in range(frame_start, frame_end + 1):
            context.scene.frame_set(f)
            fcs = _bone_fcurves(arm)
            for limb in limbs:
                w = float(arm.get("cl_ik_" + limb, 0.0))
                if w <= 0.0:
                    continue
                bones = _limb(arm, m, limb)
                _fk_reset(arm, bones, f, fcs)
                context.view_layer.update()
                _solve_limb(context, arm, bones, limb, w)
                for pb in bones:
                    _key_bone(pb, f)
                baked.add(limb)
        for limb in limbs:
            for pb in _limb(arm, m, limb):
                for c in [c for c in pb.constraints if c.name.startswith("CL ")]:
                    pb.constraints.remove(c)
            if "cl_ik_" + limb in arm.keys():
                del arm["cl_ik_" + limb]
            for suffix in ("", "_pole"):
                ob = bpy.data.objects.get(PREFIX + limb + suffix)
                if ob:
                    bpy.data.objects.remove(ob)
        if "cl_rig" in arm.keys():
            del arm["cl_rig"]
        _last.pop(arm.name, None)
    finally:
        _busy[0] = was
    context.view_layer.update()
    return [l for l in limbs if l in baked]
