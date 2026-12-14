"""Kimodo path end to end, no UI needed.

    blender -b -P tests/blender_kimodo.py -- [out_dir]
or, with the bpy pip module:
    python tests/blender_kimodo.py [out_dir]

Writes a Kimodo-style SOMA BVH + NPZ (tests/make_kimodo_clip.py), imports
it with the add-on's "Import Kimodo BVH" button, checks that the SOMA
bones map without a JSON file and that the NPZ contacts are used, runs
Fix and checks the numbers. Then imports the same BVH again at scale 1
(as if someone forgot the 0.01) and checks the cm fallback.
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

import os
import sys

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import cascadeur_lite as cl  # noqa: E402
from cascadeur_lite import mapping, solver  # noqa: E402
import make_kimodo_clip  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
OUT = argv[0] if argv else os.path.join(HERE, "out")


def run(bvh, scale_ok=True):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    cl.register()
    sc = bpy.context.scene
    sc.frame_start = 1
    if scale_ok:
        res = bpy.ops.cascadeur_lite.import_kimodo(filepath=bvh)
        assert res == {"FINISHED"}, res
    else:
        import addon_utils
        addon_utils.enable("io_anim_bvh", default_set=True)
        bpy.ops.import_anim.bvh(filepath=bvh, global_scale=1.0, update_scene_fps=True,
                                update_scene_duration=True)
        a, b = bpy.context.active_object.animation_data.action.frame_range
        sc.frame_start, sc.frame_end = int(a), int(b)
    ob = bpy.context.active_object
    assert ob.type == "ARMATURE"
    m = mapping.get_map(ob, bpy.data.texts)
    print("scheme:", mapping.detect_scheme([b.name for b in ob.data.bones]),
          "| thigh_L =", m["thigh_L"], "| shin_L =", m["shin_L"])
    assert m["thigh_L"] == "LeftLeg" and m["shin_L"] == "LeftShin"
    assert not mapping.missing_for_solver(m)
    assert abs(sc.render.fps / sc.render.fps_base - 30) < 0.01
    sc.cascadeur_lite.blend_frames = 6
    s = solver.Settings(sc)
    before = solver.analyze(bpy.context, ob, m, s)
    print("\n--- BEFORE ---\n" + solver.report_text(before))
    res = bpy.ops.cascadeur_lite.fix()
    assert res == {"FINISHED"}, res
    s = solver.Settings(sc)
    after = solver.analyze(bpy.context, ob, m, s)
    g_after, _, _ = solver.gravity_after(bpy.context, ob, m, s, before["flights"])
    print("\n--- AFTER ---\n" + solver.report_text(after, g_after))

    k = 100 * before["m_per_bu"]
    assert len(before["flights"]) == 1, before["flights"]
    fl = before["flights"][0]
    assert fl["apex_anim"] * k > fl["apex_phys"] * k + 10
    assert abs(g_after[0] - 9.81) < 0.2, g_after
    for e in ("foot_L", "foot_R"):
        assert before["slide"][e] * k > 1.5, before["slide"]
        assert after["slide"][e] * k < 0.5, after["slide"]
    assert not before["open_air"], before["open_air"]
    cl.unregister()
    return ob, before, after, g_after


def main():
    bvh = make_kimodo_clip.main(OUT)
    ob, before, after, g = run(bvh, scale_ok=True)
    assert before["hint_src"] == "kimodo_jump.npz", before["hint_src"]
    assert not before["cm_guess"]
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "kimodo_after.blend"))
    rep1 = solver.report_text(after, g)

    ob, before2, after2, g2 = run(bvh, scale_ok=False)
    assert before2["cm_guess"] and before2["hint_src"] is None

    with open(os.path.join(OUT, "kimodo_report.txt"), "w") as fh:
        fh.write(rep1 + "\n\n--- imported at scale 1 (cm fallback) ---\n" +
                 solver.report_text(after2, g2) + "\n")
    print("\nPASS")


main()
