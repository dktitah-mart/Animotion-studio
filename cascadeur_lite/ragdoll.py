"""0.15: hand the end of a fall to physics (animation -> ragdoll -> keys).

The animation decides where the body goes (the push, the turn, the direction of the
fall); from `start` on, Blender's rigid bodies take over, so the landing is a real
"slap": the limbs carry on with the speed the animation gave them, hit the floor, bounce
a little and settle under gravity, each joint held in its range.

How: one rigid body per main bone (pelvis, chest, head, upper arms, forearms, thighs,
shins), shaped from the bone; joints are generic constraints whose limits are measured
from the pose at the hand-off (knees and elbows are hinges that can bend further but not
past straight); each body is in its own collision group and the floor in all of them, so
the limbs hit the floor but never each other (an arm that starts inside the chest would
otherwise blow the ragdoll apart). Up to `start` the bodies are kinematic and follow the
bones, so Bullet knows their speed when they turn dynamic: no jolt at the hand-off. The
simulation is then read back onto the bones and keyed every frame; bones without a body
(spine links, neck, hands, feet, fingers) keep the turn they had at the hand-off. All
helper objects are removed afterwards; the result is plain keys on the armature.
"""
import math

import bpy
from mathutils import Matrix, Vector

# role, parent role, radius (m, for 0.9 m legs), mass (kg), shape, joint limits (deg) or
# "hinge:<max bend>"
BODIES = (
    ("hips", None, 0.13, 13.0, "BOX", None),
    ("chest", "hips", 0.14, 15.0, "BOX", ((-25, 35), (-25, 25), (-20, 20))),
    ("head", "chest", 0.1, 5.0, "SPHERE", ((-40, 40), (-60, 60), (-35, 35))),
    ("upper_arm_L", "chest", 0.05, 2.4, "CAPSULE", ((-80, 80), (-70, 70), (-80, 80))),
    ("upper_arm_R", "chest", 0.05, 2.4, "CAPSULE", ((-80, 80), (-70, 70), (-80, 80))),
    ("forearm_L", "upper_arm_L", 0.04, 1.7, "CAPSULE", "hinge:145"),
    ("forearm_R", "upper_arm_R", 0.04, 1.7, "CAPSULE", "hinge:145"),
    ("thigh_L", "hips", 0.075, 9.0, "CAPSULE", ((-70, 70), (-35, 35), (-40, 40))),
    ("thigh_R", "hips", 0.075, 9.0, "CAPSULE", ((-70, 70), (-35, 35), (-40, 40))),
    ("shin_L", "thigh_L", 0.055, 4.6, "CAPSULE", "hinge:150"),
    ("shin_R", "thigh_R", 0.055, 4.6, "CAPSULE", "hinge:150"),
)


def _pb(arm, m, role):
    n = m.get(role)
    return arm.pose.bones.get(n) if n else None


def _bone_world(arm, pb):
    return arm.matrix_world @ pb.matrix


def _length(arm, pb, m, role):
    """Bone length, or for the hips and chest the distance to the next body up."""
    W = arm.matrix_world
    nxt = {"hips": "chest", "chest": "neck"}.get(role)
    if nxt and _pb(arm, m, nxt) is not None:
        return ((W @ _pb(arm, m, nxt).head) - (W @ pb.head)).length
    if role == "head":
        return max(0.18, pb.bone.length * max(W.to_scale()))
    return pb.bone.length * max(W.to_scale())


def auto_start(arm, m, frames, share=0.55):
    """The first frame the chest is below `share` of its height in the first frame: the
    body is on its way down and the animation has given it its direction."""
    sc = bpy.context.scene
    ch = _pb(arm, m, "chest") or _pb(arm, m, "hips")
    sc.frame_set(frames[0])
    h0 = (_bone_world(arm, ch).translation).z
    for f in range(frames[0], frames[1] + 1):
        sc.frame_set(f)
        if _bone_world(arm, ch).translation.z < h0 * share:
            return f
    return None


def _make_body(name, shape, L, r, coll_index):
    if shape == "SPHERE":
        bpy.ops.mesh.primitive_uv_sphere_add(radius=r, segments=12, ring_count=8)
    elif shape == "BOX":
        bpy.ops.mesh.primitive_cube_add(size=1)
        ob = bpy.context.object
        ob.scale = (r * 2, r * 1.3, L)          # local Z along the bone
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    else:
        bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=max(L - 2 * r, 0.02) + 2 * r, vertices=10)
    ob = bpy.context.object
    ob.name = name
    bpy.ops.rigidbody.object_add()
    rb = ob.rigid_body
    rb.collision_shape = shape
    rb.friction = 0.9
    rb.restitution = 0.05
    rb.linear_damping = 0.2
    rb.angular_damping = 0.5
    rb.use_margin = True
    rb.collision_margin = 0.004
    cc = [False] * 20
    cc[coll_index] = True
    rb.collision_collections = cc
    return ob


LOWER = ("hips", "thigh_L", "thigh_R", "shin_L", "shin_R")


def _smooth(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def ragdoll(arm, m, start, end, floor=0.0, insert_keys=True, gravity=9.81, keep_helpers=False,
            leg_length=None, blend=0, pin=0, pin_follow=False):
    """Hand the armature to physics from frame `start` to `end` and key the result.
    0.28.1: `blend` frames: the trunk, head and arms go from the animation to physics
    gradually (a hit body sags, it does not drop like a puppet with cut strings); `pin`
    frames: the pelvis and legs keep following the animation that long after `start` (the
    feet stay on the ground, the trunk already hangs on them), then go to physics too. They
    hold the pose of the hit (pin_follow=False, the default: the legs give way under the
    weight, they are not thrown) or keep following the animation (pin_follow=True).
    Returns {"start", "end", "bodies", "rest_frame": first frame it lies still or None,
    "max_jump_deg": the biggest turn of any body between two frames right after the hand-off
    (a jolt check)}."""
    sc = bpy.context.scene
    W = arm.matrix_world
    k = (leg_length / 0.9) if leg_length else 1.0
    view = bpy.context.view_layer
    pre = 3                                       # kinematic frames before the hand-off
    f0 = max(sc.frame_start, start - pre)
    if sc.rigidbody_world is None:
        bpy.ops.rigidbody.world_add()
    rbw = sc.rigidbody_world
    rbw.enabled = True
    if rbw.collection is None:
        rbw.collection = bpy.data.collections.new("CL_RigidBodyWorld")
    rbw.substeps_per_frame = 12
    rbw.solver_iterations = 30
    rbw.point_cache.frame_start = f0
    rbw.point_cache.frame_end = end
    sc.gravity = (0, 0, -gravity)
    helpers = []
    # floor
    bpy.ops.mesh.primitive_plane_add(size=60, location=(W.translation.x, W.translation.y, floor))
    gnd = bpy.context.object
    gnd.name = "CL_rd_floor"
    bpy.ops.rigidbody.object_add()
    gnd.rigid_body.type = "PASSIVE"
    gnd.rigid_body.friction = 0.9
    gnd.rigid_body.restitution = 0.05
    gnd.rigid_body.collision_collections = [True] * 20
    gnd.hide_render = True
    helpers.append(gnd)

    # bodies, shaped from the pose at the hand-off
    sc.frame_set(start)
    view.update()
    bodies = {}
    Rz2y = Matrix.Rotation(math.radians(-90), 4, "X")     # local Z of the body = bone Y
    for i, (role, par, r, mass, shape, lim) in enumerate(BODIES):
        pb = _pb(arm, m, role)
        if pb is None or (par and par not in bodies):
            continue
        L = _length(arm, pb, m, role)
        ob = _make_body("CL_rd_" + role, shape, L, r * k, i)
        ob.rigid_body.mass = mass
        ob.hide_render = True
        Bw = _bone_world(arm, pb)
        rot = Bw.to_3x3().normalized().to_4x4()
        mid = (W @ pb.head) + (rot.to_3x3() @ Vector((0, 1, 0))) * (L / 2)
        Mo = Matrix.Translation(mid) @ rot @ Rz2y
        ob.matrix_world = Mo
        bodies[role] = {"ob": ob, "pb": pb, "off": Mo.inverted() @ Matrix.LocRotScale(Bw.translation, Bw.to_quaternion(), Vector((1, 1, 1))),
                        "par": par, "lim": lim}
        helpers.append(ob)
    view.update()

    # kinematic: follow the bones up to the hand-off, keyed so Bullet sees their speed
    # (0.28.1: the pelvis and legs up to start + pin)
    pin = max(0, int(pin))
    rel = {role: start + (pin if role in LOWER else 0) for role in bodies}
    for f in range(f0, start + pin + 1):
        sc.frame_set(f)
        view.update()
        if f > start and not pin_follow:
            sc.frame_set(start)
            view.update()
        for role, b in bodies.items():
            if f > rel[role]:
                continue
            Bw = _bone_world(arm, b["pb"])
            Mb = Matrix.LocRotScale(Bw.translation, Bw.to_quaternion(), Vector((1, 1, 1)))
            b["ob"].matrix_world = Mb @ b["off"].inverted()
            b["ob"].keyframe_insert("location", frame=f)
            b["ob"].keyframe_insert("rotation_euler", frame=f)
            b["ob"].rigid_body.kinematic = True
            b["ob"].rigid_body.keyframe_insert("kinematic", frame=f)
    for role, b in bodies.items():
        b["ob"].rigid_body.kinematic = False
        b["ob"].rigid_body.keyframe_insert("kinematic", frame=rel[role] + 1)

    # joints, measured from the pose at the hand-off
    sc.frame_set(start)
    view.update()
    for role, b in bodies.items():
        if not b["par"]:
            continue
        pb, ppb = b["pb"], bodies[b["par"]]["pb"]
        Bw = _bone_world(arm, pb)
        piv = W @ pb.head
        bpy.ops.object.empty_add(type="PLAIN_AXES", location=piv)
        e = bpy.context.object
        e.name = "CL_rdj_" + role
        e.rotation_euler = Bw.to_3x3().normalized().to_euler()
        bpy.ops.rigidbody.constraint_add()
        c = e.rigid_body_constraint
        c.type = "GENERIC"
        c.object1 = bodies[b["par"]]["ob"]
        c.object2 = b["ob"]
        c.disable_collisions = True
        for ax in "xyz":
            setattr(c, f"use_limit_lin_{ax}", True)
            setattr(c, f"limit_lin_{ax}_lower", 0.0)
            setattr(c, f"limit_lin_{ax}_upper", 0.0)
            setattr(c, f"use_limit_ang_{ax}", True)
        lim = b["lim"]
        if isinstance(lim, str):              # a hinge about the bone's X: bends on, never past straight
            mx = float(lim.split(":")[1])
            uY = (Bw.to_3x3().normalized() @ Vector((0, 1, 0)))
            pY = ((W @ ppb.matrix).to_3x3().normalized() @ Vector((0, 1, 0)))
            th = math.degrees(uY.angle(pY, 0.0))
            u = uY.cross(pY)
            X = Bw.to_3x3().normalized() @ Vector((1, 0, 0))
            s = 1.0 if u.dot(X) >= 0 else -1.0
            a, bnd = s * th, -s * (mx - th)
            c.limit_ang_x_lower, c.limit_ang_x_upper = math.radians(min(a, bnd)), math.radians(max(a, bnd))
            c.limit_ang_y_lower, c.limit_ang_y_upper = math.radians(-6), math.radians(6)
            c.limit_ang_z_lower, c.limit_ang_z_upper = math.radians(-6), math.radians(6)
        else:
            for ax, (lo, hi) in zip("xyz", lim):
                setattr(c, f"limit_ang_{ax}_lower", math.radians(lo))
                setattr(c, f"limit_ang_{ax}_upper", math.radians(hi))
        helpers.append(e)

    # the bones without a body keep their turn from the hand-off
    body_bones = {b["pb"].name for b in bodies.values()}
    held = {pb.name: (pb.rotation_quaternion.copy() if pb.rotation_mode == "QUATERNION" else None,
                      pb.rotation_euler.copy(), pb.location.copy())
            for pb in arm.pose.bones if pb.name not in body_bones}

    # 0.28.1: the animation's own pose after the hand-off, for the blend and the pinned feet
    blend = max(0, int(blend))
    anim = {}
    if blend or pin:
        for f in range(start + 1, end + 1):
            sc.frame_set(f)
            view.update()
            anim[f] = {"w": {r: _bone_world(arm, bodies[r]["pb"]).to_quaternion() for r in bodies},
                       "loc": {n: (arm.pose.bones[n].rotation_quaternion.copy()
                                   if arm.pose.bones[n].rotation_mode == "QUATERNION" else None,
                                   arm.pose.bones[n].rotation_euler.copy(),
                                   arm.pose.bones[n].location.copy()) for n in held}}
        if pin:                     # the feet keep the turn they have when the legs let go
            fp = min(start + pin, end) if pin_follow else start
            feet = {pb.name for r in ("foot_L", "foot_R", "toe_L", "toe_R")
                    for pb in [_pb(arm, m, r)] if pb is not None}
            for n in feet & set(held):
                held[n] = anim[fp]["loc"][n] if fp in anim else held[n]
        else:
            feet = set()
    else:
        feet = set()

    # run it frame by frame and read it back (a fresh cache: the joints are new)
    rbw.point_cache.frame_start = f0 - 1
    rbw.point_cache.frame_start = f0
    rbw.point_cache.frame_end = end
    order = [r for r, *_ in BODIES if r in bodies]
    track = {r: [] for r in order}
    mats = {}
    for f in range(f0, end + 1):
        sc.frame_set(f)
        view.update()
        if f > start:
            mats[f] = {r: bodies[r]["ob"].matrix_world.copy() for r in order}
    # write the keys (parents first: a child's head comes from its parent's turn)
    if arm.animation_data and arm.animation_data.action:
        act = arm.animation_data.action
    else:
        act = None
    from . import solver
    for f in range(start + 1, end + 1):
        sc.frame_set(f)
        wu = _smooth((f - start) / float(blend)) if blend else 1.0      # trunk, head, arms
        for name, (q, e_, loc) in held.items():
            pb = arm.pose.bones[name]
            src = anim.get(f, {}).get("loc", {}).get(name)
            w = 0.0 if (name in feet and f <= start + pin) else wu
            if name in feet and not pin_follow:
                w = 1.0             # held at the pose of the hit
            if src is not None and w < 1.0:
                if q is not None:
                    pb.rotation_quaternion = src[0].slerp(q, w)
                else:
                    pb.rotation_euler = src[1].to_quaternion().slerp(e_.to_quaternion(), w).to_euler(pb.rotation_mode)
                pb.location = src[2].lerp(loc, w)
                continue
            if q is not None:
                pb.rotation_quaternion = q
            else:
                pb.rotation_euler = e_
            pb.location = loc
        view.update()
        for r in order:
            b = bodies[r]
            pb = b["pb"]
            Mb = mats[f][r] @ b["off"]
            cur = arm.matrix_world @ pb.matrix
            t = Mb.translation if r == "hips" else cur.translation
            qr = Mb.to_quaternion()
            if r not in LOWER and wu < 1.0 and f in anim:
                qr = anim[f]["w"][r].slerp(qr, wu)
            pb.matrix = arm.matrix_world.inverted() @ Matrix.LocRotScale(t, qr, cur.to_scale())
            view.update()
            track[r].append(Mb.to_quaternion())
        if insert_keys:
            for pb in arm.pose.bones:
                solver._key_bone(pb, f)
    # checks: a jolt at the hand-off, and when it lies still
    jump = 0.0
    for r in order:
        qs = track[r][:4]
        for a_, b_ in zip(qs, qs[1:]):
            ang = math.degrees(a_.rotation_difference(b_).angle) % 360.0
            jump = max(jump, min(ang, 360.0 - ang))
    rest = None
    hs = [mats[f]["hips"].translation for f in sorted(mats)]
    for i in range(len(hs) - 6):
        if all((hs[j + 1] - hs[j]).length < 0.002 for j in range(i, i + 6)):
            rest = start + 1 + i
            break
    if not keep_helpers:
        for ob in helpers:
            bpy.data.objects.remove(ob, do_unlink=True)
        bpy.ops.rigidbody.world_remove()
    sc.frame_set(start)
    return {"start": start, "end": end, "bodies": order, "rest_frame": rest,
            "max_jump_deg": round(jump, 1)}
