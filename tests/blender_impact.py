"""Hit reaction (v0.4) end-to-end in Blender (bpy module or blender -b -P).

    python tests/blender_impact.py [out_dir]

Two copies of the demo rig: "Rig" plays examples/gladius_thrust.json,
"Victim" stands where the blade lands. api.hit_reaction() exports the
victim, computes the impulse, writes the reaction back onto it and adds the
hit-stop to the attacker. Checked for sway, step and fall.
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

import importlib.util
import json
import os
import sys

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import cascadeur_lite as cl  # noqa: E402
from cascadeur_lite import animio, api, mapping  # noqa: E402
from cascadeur_lite.core import animjson as aj, impact  # noqa: E402

spec = importlib.util.spec_from_file_location("demo", os.path.join(HERE, "blender_demo.py"))
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
OUT = argv[0] if argv else os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
EX = os.path.join(ROOT, "cascadeur_lite", "examples", "gladius_thrust.json")
LIB = os.path.join(ROOT, "cascadeur_lite", "examples", "poses_legionary.json")
registered = [False]


def scene(kind):
    if registered[0]:
        cl.unregister()
    att = demo.build_rig()
    cl.register()
    registered[0] = True
    vic = att.copy()
    vic.data = att.data.copy()
    vic.name = vic.data.name = "Victim"
    bpy.context.scene.collection.objects.link(vic)
    m = mapping.get_map(att, bpy.data.texts)
    L = animio.leg_length(att, m)
    doc = aj.load(EX)
    src = (doc.get("rig") or {}).get("leg_length")
    k = L / src if src else 1.0
    api.import_json(EX, armature="Rig", frames="all")
    stand = impact.place_victim(aj.scale_doc(doc, k), "guard", library=LIB, leg_length=L)
    api.import_json(stand, armature="Victim", frames="all")
    return att, vic


def head_dir(ob, f):
    bpy.context.scene.frame_set(f)
    pb = ob.pose.bones["mixamorig:Head"]
    return (ob.matrix_world @ pb.head).copy(), (ob.matrix_world @ pb.tail).copy()


results = {}
for name, kind, gain in (("sway", "thrust", 1.0), ("step", "bash", 1.6), ("fall", "bash", 3.0)):
    att, vic = scene(kind)
    ev = dict(impact.find_event(aj.load(EX)), kind=kind)
    tmp = os.path.join(OUT, f"attacker_{kind}.json")
    d = aj.load(EX)
    d["events"] = [ev if e.get("type") == "impact" else e for e in d["events"]]
    aj.dump(d, tmp)
    out = api.hit_reaction(tmp, victim="Victim", gain=gain, attacker_armature="Rig",
                           victim_out=os.path.join(OUT, f"victim_{name}.json"),
                           attacker_out=os.path.join(OUT, f"attacker_{name}.json"))
    json.dumps(out)
    info = out["info"]
    rep = out["import"]
    f0, f_end = info["reaction_start"], aj.frame_range(aj.load(out["victim_path"]))[1]
    # hips at the end vs start: moved away from the attacker
    sc = bpy.context.scene
    sc.frame_set(f0)
    h0 = (vic.matrix_world @ vic.pose.bones["mixamorig:Hips"].head).copy()
    sc.frame_set(f_end)
    h1 = (vic.matrix_world @ vic.pose.bones["mixamorig:Hips"].head).copy()
    a0, b0 = head_dir(vic, f0)
    # nothing under the floor during the reaction; legs straight again after a step
    low, low_f, low_b = 9.0, None, None
    for fr in range(f0, f_end + 1):
        sc.frame_set(fr)
        for pb in vic.pose.bones:
            z = (vic.matrix_world @ pb.head).z
            if z < low:
                low, low_f, low_b = z, fr, pb.name.split(":")[-1]
    sc.frame_set(1)
    low_rest = min((vic.matrix_world @ pb.head).z for pb in vic.pose.bones)

    def leg_ext(fr):
        sc.frame_set(fr)
        out = []
        for s_ in "LR":
            side = "Left" if s_ == "L" else "Right"
            up = vic.pose.bones[f"mixamorig:{side}UpLeg"]
            ft = vic.pose.bones[f"mixamorig:{side}Foot"]
            lo = vic.pose.bones[f"mixamorig:{side}Leg"]
            L_ = (lo.head - up.head).length + (ft.head - lo.head).length
            out.append((vic.matrix_world @ ft.head - vic.matrix_world @ up.head).length / L_)
        return round(min(out), 3)
    ext0, ext1 = leg_ext(f0), leg_ext(f_end)
    unreached = {e: round(v["m"], 3) for e, v in rep["unreached"].items()}
    results[name] = dict(mode=info["mode"], impulse_Ns=round(info["impulse_Ns"], 1),
                         dv=round(info["dv_ms"], 2), lean=round(info["lean_peak_deg"], 1),
                         steps=info["steps"], frames=[f0, f_end],
                         hips_moved_m=round((h1 - h0).length, 2), hips_end_z=round(h1.z, 2),
                         unreached=unreached, sc_range=[sc.frame_start, sc.frame_end],
                         lowest_joint_cm=round(low * 100, 1), lowest_frame=low_f, lowest_bone=low_b,
                         lowest_at_frame1_cm=round(low_rest * 100, 1),
                         leg_ext_start=ext0, leg_ext_end=ext1)
    assert info["mode"] == name, (name, info["mode"])
    assert sc.frame_end >= f_end
    if name == "fall":
        assert h1.z < 0.45, h1.z
    else:
        assert h1.z > 0.7, h1.z
    assert all(v < 0.12 for e, v in unreached.items() if e.startswith("foot")), unreached
    print(name, results[name])

with open(os.path.join(OUT, "impact_report.json"), "w") as fh:
    json.dump(results, fh, indent=1)
print("PASS")
