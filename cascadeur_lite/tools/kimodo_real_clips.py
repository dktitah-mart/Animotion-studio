"""Real Kimodo clips through the add-on, measured on the joints (not with the add-on's own numbers).

    python tests/kimodo_real_clips.py --addon <folder with cascadeur_lite> --out <dir> RUN_DIR...

RUN_DIR holds <name>.glb (kimodo_move.py --from-npz) and <name>.npz (Kimodo SOMA77 NPZ with
foot_contacts). Metrics, all from joint positions, Y up, metres -> cm:
  slide: worst drift of the foot joints inside Kimodo's own contact spans (as the animator's run_cl.py)
  hips: min..max height of the hips joint
  under: frames where any joint is more than 2 cm under the floor, and the lowest point
  pop: worst one-frame jolt of a knee (|x[f+1] - 2x[f] + x[f-1]|), the "knee pop"
Cases: fix (defaults), fix with own contacts (Kimodo contacts off), renamed armature, rig
(build at frame 10, bake, compare with the clip), npz (Export NPZ, compared with the source NPZ).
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

import json
import os
import sys
import time

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
_here = os.path.dirname(os.path.abspath(__file__))
_default = os.path.dirname(_here) if os.path.isdir(os.path.join(os.path.dirname(_here), "cascadeur_lite")) \
    else os.path.dirname(os.path.dirname(_here))      # shipped as cascadeur_lite/tools/
addon = os.path.abspath(argv[argv.index("--addon") + 1]) if "--addon" in argv else _default
out_dir = os.path.abspath(argv[argv.index("--out") + 1]) if "--out" in argv else "/tmp/cl_real"
cases = argv[argv.index("--cases") + 1].split(",") if "--cases" in argv else \
    ["fix", "own", "rename", "rig", "npz"]
runs = [a for i, a in enumerate(argv) if not a.startswith("--") and
        (i == 0 or argv[i - 1] not in ("--addon", "--out", "--cases"))]
sys.path.insert(0, addon)
import cascadeur_lite as cl  # noqa: E402
from cascadeur_lite import api, mapping  # noqa: E402

C = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
SOMA = None
KNEES = ("LeftShin", "RightShin")
FEET = {"L": ["LeftFoot", "LeftToeBase"], "R": ["RightFoot", "RightToeBase"]}


def joints(arm):
    sc = bpy.context.scene
    W = arm.matrix_world
    pbs = [arm.pose.bones[n] for n in SOMA]
    fr = list(range(sc.frame_start, sc.frame_end + 1))
    X = np.zeros((len(fr), len(SOMA), 3))
    for i, f in enumerate(fr):
        sc.frame_set(f)
        for j, pb in enumerate(pbs):
            X[i, j] = C.T @ np.array(W @ pb.head)
    return X


def spans(mask):
    out, a = [], None
    for i, v in enumerate(list(mask) + [False]):
        if v and a is None:
            a = i
        if not v and a is not None:
            if i - a >= 2:
                out.append((a, i - 1))
            a = None
    return out


def metrics(X, fc):
    fc = np.asarray(fc) > 0.5
    cm = {"L": fc[:, :3].any(1), "R": fc[:, 3:].any(1)}
    worst = 0.0
    for s, js in FEET.items():
        for a, b in spans(cm[s][:len(X)]):
            for jn in js:
                seg = X[a:b + 1, SOMA.index(jn)][:, [0, 2]]
                worst = max(worst, float(np.linalg.norm(seg - seg.mean(0), axis=1).max()))
    low = X[:, :, 1].min(1)
    pop = 0.0
    for k in KNEES:
        p = X[:, SOMA.index(k)]
        if len(p) > 2:
            pop = max(pop, float(np.linalg.norm(p[2:] - 2 * p[1:-1] + p[:-2], axis=1).max()))
    h = X[:, 0, 1]
    return {"slide_cm": round(worst * 100, 1), "hips_cm": [round(h.min() * 100, 1), round(h.max() * 100, 1)],
            "under_frames": int((low < -0.02).sum()), "lowest_cm": round(float(low.min()) * 100, 1),
            "knee_pop_cm": round(pop * 100, 1)}


def fresh(glb):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        cl.register()
    except ValueError:      # already registered: the classes outlive a factory reset
        pass
    imp = api.import_kimodo_glb(glb)
    return imp, bpy.data.objects[imp["armature"]]


def run(run_dir):
    global SOMA
    name = os.path.basename(os.path.normpath(run_dir))
    glb = os.path.join(run_dir, name + ".glb")
    src = np.load(os.path.join(run_dir, name + ".npz"))
    fc = src["foot_contacts"]
    res = {"clip": name}
    imp, arm = fresh(glb)
    if SOMA is None:
        from cascadeur_lite.core import kimodo
        SOMA = getattr(kimodo, "SOMA77", None) or [b.name for b in arm.data.bones]
    X0 = joints(arm)
    res["import"] = {k: imp[k] for k in ("contacts", "warnings")}
    res["roundtrip_cm"] = round(float(np.abs(X0 - src["posed_joints"][:len(X0)]).max() * 100), 2)
    res["before"] = metrics(X0, fc)
    np.save(os.path.join(out_dir, f"{name}_before.npy"), X0)

    def do_fix(label, setup=None):
        imp, arm = fresh(glb)
        if setup:
            setup(arm)
        t = time.time()
        a = api.analyze(arm.name)
        f = api.fix(arm.name)
        X1 = joints(bpy.data.objects[arm.name] if arm.name in bpy.data.objects else arm)
        r = metrics(X1, fc)
        r["changed_max_cm"] = round(float(np.abs(X1 - X0).max() * 100), 1)
        r["flights"] = len(a["flights"])
        r["report"] = a["report"].splitlines()[2:]
        r["seconds"] = round(time.time() - t, 1)
        res[label] = r
        np.save(os.path.join(out_dir, f"{name}_{label}.npy"), X1)
        return arm, X1

    if "fix" in cases:
        do_fix("fix")
    if "own" in cases:
        do_fix("own", lambda arm: setattr(bpy.context.scene.cascadeur_lite, "use_contact_hints", False))
    if "rename" in cases:
        do_fix("rename", lambda arm: setattr(arm, "name", "SOMA"))
    if "rig" in cases:
        imp, arm = fresh(glb)
        sc = bpy.context.scene
        sc.frame_set(sc.frame_start + 10)
        bpy.context.view_layer.objects.active = arm
        before = {pb.name: (arm.matrix_world @ pb.head).copy() for pb in arm.pose.bones}
        bpy.ops.cascadeur_lite.build_rig()
        bpy.context.view_layer.update()
        built = max((arm.matrix_world @ pb.head - before[pb.name]).length for pb in arm.pose.bones)
        X_rig = joints(arm)                                  # live rig, every frame
        bpy.ops.cascadeur_lite.bake()
        X2 = joints(arm)
        res["rig"] = {"build_shift_cm": round(built * 100, 2),
                      "live_vs_clip_max_cm": round(float(np.abs(X_rig - X0).max() * 100), 2),
                      "baked_vs_clip_max_cm": round(float(np.abs(X2 - X0).max() * 100), 2)}
    if "npz" in cases:
        imp, arm = fresh(glb)
        path = os.path.join(out_dir, name + "_export.npz")
        e = api.export_kimodo_npz(path, armature=arm.name)
        z = np.load(path)
        n = min(len(z["posed_joints"]), len(src["posed_joints"]))
        dG = np.abs(z["global_rot_mats"][:n] - src["global_rot_mats"][:n]).max()
        dX = np.abs(z["posed_joints"][:n] - src["posed_joints"][:n]).max()
        sc_ = src["foot_contacts"][:n] > 0.5
        ec = z["foot_contacts"][:n] > 0.5
        foot_src = np.stack([sc_[:, :3].any(1), sc_[:, 3:].any(1)], 1)
        foot_exp = np.stack([ec[:, :3].any(1), ec[:, 3:].any(1)], 1)
        res["npz"] = {"frames": e["n_frames"], "keys": sorted(z.files),
                      "joints_max_cm": round(float(dX) * 100, 3), "rot_max": round(float(dG), 4),
                      "foot_contact_frames_differ": int((foot_src != foot_exp).sum()),
                      "heel_toe_bits_differ": int((sc_[:, [0, 1, 3, 4]] != ec[:, [0, 1, 3, 4]]).sum())}
    return res


os.makedirs(out_dir, exist_ok=True)
report = {}
for rd in runs:
    r = run(rd)
    report[r["clip"]] = r
    print(json.dumps({k: v for k, v in r.items()}, ensure_ascii=False)[:3000])
json.dump(report, open(os.path.join(out_dir, "real_clips.json"), "w"), indent=1, ensure_ascii=False)
print("DONE")
