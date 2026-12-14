"""JSON format end-to-end in Blender (bpy module or blender -b -P).

    python tests/blender_json.py [out_dir]

A: FK -> JSON (every frame) -> fresh rig -> FK: skeleton matches.
B: FK -> JSON with 10 auto keys -> fresh rig: motion close, feet planted.
C: example gladius_thrust.json onto the demo rig through the agent API.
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
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import cascadeur_lite as cl  # noqa: E402
from cascadeur_lite import animio, api, mapping, solver  # noqa: E402
from cascadeur_lite.core import animjson as aj  # noqa: E402

spec = importlib.util.spec_from_file_location("demo", os.path.join(HERE, "blender_demo.py"))
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
OUT = argv[0] if argv else os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
_registered = [False]


def fresh(animate=False):
    if _registered[0]:
        cl.unregister()
    ob = demo.build_rig()
    cl.register()
    _registered[0] = True
    bpy.context.view_layer.objects.active = ob
    if animate:
        demo.animate(ob)
    return ob, mapping.get_map(ob, bpy.data.texts)


def heads(ob, m, frames):
    out = {}
    for f in frames:
        bpy.context.scene.frame_set(f)
        out[f] = {r: (ob.matrix_world @ ob.pose.bones[n].head).copy() for r, n in m.items()}
    return out


def max_err(h1, h2, roles=None):
    worst = (0.0, None, None)
    for f in h1:
        for r, v in h1[f].items():
            if roles and r not in roles:
                continue
            d = (v - h2[f][r]).length
            if d > worst[0]:
                worst = (d, f, r)
    return worst


lines = []
frames = list(range(1, demo.END + 1))

# ---- A: lossless-ish round trip, every frame
ob, m = fresh(animate=True)
ref = heads(ob, m, frames)
docA, infoA = animio.export_anim(bpy.context, ob, m, keys="all", contacts=False)
assert aj.validate(docA) == [], aj.validate(docA)
assert len(docA["keys"]) == demo.END
pathA = os.path.join(OUT, "demo_all.json")
aj.dump(docA, pathA)
ob, m = fresh()
rep = animio.import_anim(bpy.context, ob, m, pathA, frames="all")
got = heads(ob, m, frames)
eA = max_err(ref, got)
lines.append(f"A every frame, no contacts: {len(docA['keys'])} keys; "
             f"worst bone error {eA[0] * 1000:.2f} mm ({eA[2]} f{eA[1]})")
assert eA[0] < 0.005, eA

# ---- B: 10 auto keys, then back on every frame
ob, m = fresh(animate=True)
s = solver.Settings(bpy.context.scene)
slide_before = solver.analyze(bpy.context, ob, m, s)["slide"]
docB, infoB = animio.export_anim(bpy.context, ob, m, keys="auto", n_keys=10)
pathB = os.path.join(OUT, "demo_10keys.json")
aj.dump(docB, pathB)
ob, m = fresh()
animio.import_anim(bpy.context, ob, m, pathB, frames="all")
got = heads(ob, m, frames)
eB = max_err(ref, got, roles={"hips", "hand_L", "hand_R", "foot_L", "foot_R"})
s = solver.Settings(bpy.context.scene)
after = solver.analyze(bpy.context, ob, m, s)
kf = [k["frame"] for k in docB["keys"]]
lines.append(f"B auto 10 keys at {kf} (locked {infoB['locked']}), JSON curve error "
             f"{infoB['max_error_m'] * 100:.1f} cm; on the rig worst effector {eB[0] * 100:.1f} cm "
             f"({eB[2]} f{eB[1]}); foot slide {max(slide_before.values()) * 100:.1f} cm -> "
             f"{max(after['slide'].values()) * 1000:.1f} mm")
assert len(kf) == 10
for f in infoB["locked"]:
    assert f in kf
assert max(after["slide"].values()) < 0.003, after["slide"]
assert eB[0] < 0.08, eB
# take-off and landing stay where they were
for e in ("foot_L", "foot_R"):
    assert after["contacts"][e].sum() > 0

# keys-only import also works (Blender interpolates FK between keys)
ob, m = fresh()
repK = animio.import_anim(bpy.context, ob, m, pathB, frames="keys")
assert repK["frames_written"] == 10

# ---- C: agent API on the example thrust
ob, m = fresh()
d = api.describe()
assert d["armature"] == "Rig" and not d["missing"]
ex = os.path.join(ROOT, "cascadeur_lite", "examples", "gladius_thrust.json")
rC = api.import_json(ex, frames="all")
marks = [mk.name for mk in bpy.context.scene.timeline_markers]
assert "CLJ impact:hand_R" in marks, marks
assert bpy.data.texts.get(solver.HINTS_TEXT) is not None
an = api.analyze()
res = api.export_json(keys="auto", n_keys=6)
json.dumps(res)                     # everything the API returns is JSON-safe
json.dumps(an)
rs = api.resample(ex, n_keys=5)
lines.append(f"C thrust via API: frames {rC['frames_written']}, unreached {rC['unreached']}; "
             f"contacts after import {an['contacts']}; re-export 6 keys at "
             f"{[k['frame'] for k in res['doc']['keys']]}; resample to 5 -> "
             f"{[k['frame'] for k in rs['doc']['keys']]}")
lib = os.path.join(ROOT, "cascadeur_lite", "examples", "poses_legionary.json")
pr = api.pose_from_library(lib, "shield_bash", 40, root=(0, -1, 0))
lines.append(f"C pose template shield_bash at frame 40: reach error "
             f"{ {k: round(v, 3) for k, v in pr['reach_error_m'].items()} }")
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "json_thrust.blend"))

text = "\n".join(lines)
print(text)
with open(os.path.join(OUT, "json_report.txt"), "w") as fh:
    fh.write(text + "\n")
print("PASS")
