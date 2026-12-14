"""End-to-end check in Blender, no UI needed.

    blender -b -P tests/blender_demo.py -- [out_dir]
or, with the bpy pip module:
    python tests/blender_demo.py [out_dir]

Builds a simple Mixamo-named rig, animates a "floaty" jump with sliding
feet (the usual flaws of hand keys and cheap mocap), runs Analyze and
Fix, prints the report and checks the numbers. Saves demo_before.blend
and demo_after.blend to out_dir (default: tests/out).
"""

# Blender may crash on its own exit (segfault, code 139) after a test has finished, so the
# exit code would not say whether the test passed. The test runs under this guard instead and
# leaves with 0 (passed) or 1 (failed) before Blender's teardown.
if __name__ == "__main__" and not globals().get("_CL_GUARDED"):
    import os as _os, sys as _sys, traceback as _tb
    _ok = False
    try:
        with open(__file__, encoding="utf-8") as _fh:
            _code = compile(_fh.read(), __file__, "exec")
        exec(_code, {"__name__": "__main__", "__file__": __file__, "_CL_GUARDED": True,
                     "__builtins__": __builtins__})
        _ok = True
    except SystemExit as _e:
        _ok = _e.code in (None, 0)
    except BaseException:
        _tb.print_exc()
    _sys.stdout.flush()
    _sys.stderr.flush()
    _os._exit(0 if _ok else 1)

import math
import os
import sys

import bpy
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import cascadeur_lite as cl  # noqa: E402
from cascadeur_lite import mapping, solver, rig  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
OUT = argv[0] if argv else os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

FPS = 30
TAKEOFF, LANDING, END = 20, 36, 70


def build_rig():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps = FPS
    sc.frame_start, sc.frame_end = 1, END
    data = bpy.data.armatures.new("Rig")
    ob = bpy.data.objects.new("Rig", data)
    sc.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode="EDIT")
    eb = data.edit_bones

    def bone(name, h, t, parent=None, conn=False):
        b = eb.new("mixamorig:" + name)
        b.head, b.tail = h, t
        if parent:
            b.parent = eb["mixamorig:" + parent]
            b.use_connect = conn
        return b

    bone("Hips", (0, 0, 1.0), (0, 0, 1.1))
    bone("Spine", (0, 0, 1.1), (0, 0, 1.25), "Hips", True)
    bone("Spine2", (0, 0, 1.25), (0, 0, 1.45), "Spine", True)
    bone("Neck", (0, 0, 1.45), (0, 0, 1.55), "Spine2", True)
    bone("Head", (0, 0, 1.55), (0, 0, 1.75), "Neck", True)
    for side, x in (("Left", 0.1), ("Right", -0.1)):
        bone(side + "UpLeg", (x, 0, 1.0), (x, -0.02, 0.55), "Hips")
        bone(side + "Leg", (x, -0.02, 0.55), (x, 0, 0.1), side + "UpLeg", True)
        bone(side + "Foot", (x, 0, 0.1), (x, -0.12, 0.02), side + "Leg", True)
        bone(side + "ToeBase", (x, -0.12, 0.02), (x, -0.2, 0.02), side + "Foot", True)
        ax = 2 * x
        bone(side + "Arm", (ax, 0, 1.42), (ax + 2.5 * x, 0, 1.42), "Spine2")
        bone(side + "ForeArm", (ax + 2.5 * x, 0, 1.42), (ax + 5 * x, 0, 1.42), side + "Arm", True)
        bone(side + "Hand", (ax + 5 * x, 0, 1.42), (ax + 6 * x, 0, 1.42), side + "ForeArm", True)
    bpy.ops.object.mode_set(mode="POSE")
    for pb in ob.pose.bones:
        pb.rotation_mode = "QUATERNION"
    return ob


def hips_z(f):
    if f <= TAKEOFF:  # stand, crouch to 0.86 at 12, push to 1.0 at take-off
        if f <= 12:
            return 1.0 - 0.14 * math.sin(0.5 * math.pi * (f - 1) / 11)
        return 0.86 + 0.14 * (f - 12) / (TAKEOFF - 12)
    if f < LANDING:   # floaty arc: 55 cm, eased like a hand-keyed jump
        s = (f - TAKEOFF) / (LANDING - TAKEOFF)
        return 1.0 + 0.55 * math.sin(math.pi * s)
    if f <= 44:
        return 1.0 - 0.15 * math.sin(math.pi * (f - LANDING) / 16)
    return min(1.0, 0.85 + 0.15 * (f - 44) / 8)


def hips_y(f):
    if f <= TAKEOFF:
        return 0.0
    if f >= LANDING:
        return -0.8
    return -0.8 * (f - TAKEOFF) / (LANDING - TAKEOFF)


def animate(ob):
    """Keys the hips path and solves legs with IK onto sliding targets."""
    ctx = bpy.context
    pbs = ob.pose.bones
    hips = pbs["mixamorig:Hips"]
    for f in range(1, END + 1):
        ctx.scene.frame_set(f)
        hips.location = (0, 0, 0)
        hips.rotation_quaternion = (1, 0, 0, 0)
        for pb in pbs:
            if pb != hips:
                pb.rotation_quaternion = (1, 0, 0, 0)
        ctx.view_layer.update()
        M = hips.matrix.copy()
        M.translation = Vector((0, hips_y(f), hips_z(f)))
        hips.matrix = M
        ctx.view_layer.update()
        air = TAKEOFF < f < LANDING
        for side, x in (("Left", 0.1), ("Right", -0.1)):
            up, lo, end = (pbs["mixamorig:" + side + n] for n in ("UpLeg", "Leg", "Foot"))
            if air:   # tuck the legs a bit in the air
                target = ob.matrix_world @ up.head + Vector((0, -0.1, -0.72))
            else:
                y0 = 0.0 if f <= TAKEOFF else -0.8
                slide = 0.025 * math.sin(0.9 * f + (0 if x > 0 else 1.3))  # mocap skating
                target = Vector((x, y0 + slide, 0.1))
            solver.two_bone_ik(ctx, ob, up, lo, end, target, 1.0)
            # foot keeps its rest orientation (flat on the ground)
            end.matrix = Matrix.LocRotScale(end.matrix.translation,
                                            end.bone.matrix_local.to_quaternion(), None)
            ctx.view_layer.update()
        for pb in pbs:
            pb.keyframe_insert("location", frame=f, group=pb.name)
            pb.keyframe_insert("rotation_quaternion", frame=f, group=pb.name)


def main():
    cl.register()
    ob = build_rig()
    animate(ob)
    sc = bpy.context.scene
    p = sc.cascadeur_lite
    p.weapon_mass = 2.0
    p.blend_frames = 6
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "demo_before.blend"))

    m = mapping.get_map(ob, bpy.data.texts)
    print("mapped roles:", len(m), sorted(m))
    assert not mapping.missing_for_solver(m)

    s = solver.Settings(sc)
    before = solver.analyze(bpy.context, ob, m, s)
    print("\n--- BEFORE ---\n" + solver.report_text(before))

    res = bpy.ops.cascadeur_lite.fix()
    assert res == {"FINISHED"}, res
    after = solver.analyze(bpy.context, ob, m, s)
    g_after, _, eff = solver.gravity_after(bpy.context, ob, m, s, before["flights"])
    print("\n--- AFTER ---\n" + solver.report_text(after, g_after))

    # checks
    assert len(before["flights"]) == 1
    fl = before["flights"][0]
    assert fl["apex_anim"] > fl["apex_phys"] + 0.1
    assert abs(g_after[0] - 9.81) < 0.2, g_after
    for e in ("foot_L", "foot_R"):
        assert before["slide"][e] > 0.015, before["slide"]
        assert after["slide"][e] < 0.005, after["slide"]
    print(f"\nOK: g {g_after[0]:.2f}, slide before "
          f"{max(before['slide'].values()) * 100:.1f} cm -> after "
          f"{max(after['slide'].values()) * 1000:.1f} mm")

    # 6-point rig: build, the pose must not move, then move a foot control
    sc.frame_set(5)
    pbs = ob.pose.bones
    ankle = lambda: ob.matrix_world @ pbs["mixamorig:LeftFoot"].head  # noqa: E731
    a0 = ankle().copy()
    bpy.ops.cascadeur_lite.build_rig()
    bpy.context.view_layer.update()
    d_build = (ankle() - a0).length
    assert d_build < 0.01, d_build
    ctrl = bpy.data.objects[rig.PREFIX + "leg_L"]
    ctrl.location.z += 0.15
    bpy.context.view_layer.update()
    d_ik = (ankle() - a0).length
    assert abs(d_ik - 0.15) < 0.01, d_ik
    rig.snap_fk_to_ik(bpy.context, ob, m, "leg_L")
    d_fk = (ankle() - a0).length
    assert abs(d_fk - 0.15) < 0.01, d_fk
    print(f"OK rig: pose kept after build ({d_build * 1000:.1f} mm), IK follows control "
          f"({d_ik * 100:.1f} cm), FK snap keeps it ({d_fk * 100:.1f} cm)")
    ctrl.location.z -= 0.15
    rig.snap_ik_to_fk(bpy.context, ob, m, "leg_L")
    rig.bake_to_fk(bpy.context, ob, m, sc.frame_start, sc.frame_end)
    assert not [o for o in bpy.data.objects if o.name.startswith(rig.PREFIX)]
    print("OK bake: rig removed, FK keys written")
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "demo_after.blend"))
    with open(os.path.join(OUT, "report.txt"), "w") as fh:
        fh.write("BEFORE\n" + solver.report_text(before) + "\n\nAFTER\n" +
                 solver.report_text(after, g_after) + "\n")


if __name__ == "__main__":
    main()
