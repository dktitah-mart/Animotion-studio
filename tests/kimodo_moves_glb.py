"""Check the add-on on takes in the Kimodo moves format (AssetFurnace add-on):
<run>.glb (SOMA77, Y up, metres, 30 fps) + <run>.npz.

    blender -b -P tests/kimodo_moves_glb.py -- RUN_DIR [RUN_DIR ...] [--out OUT]

RUN_DIR is a folder written by kimodo_move.py (here built with its --from-npz
from RomeVsPunic ragdoll clips, nothing written to either repo). For each run
three contact cases are checked:
  asis    the NPZ as it is (for these clips: sim.py's column order -> warning)
  kimodo  the same contacts reordered into Kimodo's [L heel, L toe, L toe end,
          R heel, R toe, R toe end], as a real Kimodo take has them
  packed  AssetFurnace's packed NPZ (quats, joints0, hips): no contacts,
          Analyze finds them from the motion
then Analyze, Fix, rig, bake, JSON both ways, and a hit reaction with the
GLB armature as the victim of examples/gladius_thrust.json.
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
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import romevspunic_ragdoll as rv  # noqa: E402


def mats_to_quats_wxyz(m):
    w = np.sqrt(np.maximum(0, 1 + m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2])) / 2
    x = np.sqrt(np.maximum(0, 1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2])) / 2
    y = np.sqrt(np.maximum(0, 1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2])) / 2
    z = np.sqrt(np.maximum(0, 1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2])) / 2
    x = np.copysign(x, m[..., 2, 1] - m[..., 1, 2])
    y = np.copysign(y, m[..., 0, 2] - m[..., 2, 0])
    z = np.copysign(z, m[..., 1, 0] - m[..., 0, 1])
    return np.stack([w, x, y, z], -1)


def make_case(run_dir, case, out):
    name = os.path.basename(os.path.normpath(run_dir))
    d = os.path.join(out, f"{name}_{case}")
    os.makedirs(d, exist_ok=True)
    stem = os.path.join(d, f"{name}_{case}")
    shutil.copyfile(os.path.join(run_dir, name + ".glb"), stem + ".glb")
    z = dict(np.load(os.path.join(run_dir, name + ".npz"), allow_pickle=False))
    if case == "kimodo":
        c = z["foot_contacts"]      # sim.py: L toe, R toe, L heel, R heel, 0, 0
        z["foot_contacts"] = np.stack([c[:, 2], c[:, 0], c[:, 0], c[:, 3], c[:, 1], c[:, 1]], 1)
    if case == "packed":
        g, x = z["global_rot_mats"], z["posed_joints"]
        z = {"quats": mats_to_quats_wxyz(g).astype(np.float16), "joints0": x[0].astype(np.float32),
             "hips": x[:, 0].astype(np.float32), "fps": np.float32(30)}
    np.savez(stem + ".npz", **z)
    return stem + ".glb"


def after(ob, out_dir):
    try:
        return {"hit": hit(out_dir, ob.name)}
    except Exception as e:  # noqa: BLE001
        return {"hit": f"error: {type(e).__name__}: {e}"}


def hit(out_dir, victim):
    sys.path.insert(0, os.path.dirname(HERE))
    from cascadeur_lite import api
    attacker = os.path.join(HERE, "..", "cascadeur_lite", "examples", "gladius_thrust.json")
    r = api.hit_reaction(attacker, victim=victim, gain=1.6, kind="bash",
                         victim_out=os.path.join(out_dir, "hit_victim.json"))
    i = r["info"]
    return {k: i.get(k) for k in ("mode", "impulse_Ns", "dv_ms", "lean_peak_deg", "steps")}


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    out = os.path.join(HERE, "..", "demo", "kimodo_moves")
    if "--out" in argv:
        k = argv.index("--out")
        out = argv[k + 1]
        argv = argv[:k] + argv[k + 2:]
    report = {}
    for run in argv:
        for case in ("asis", "kimodo", "packed"):
            glb = make_case(run, case, out)
            d = os.path.dirname(glb)
            r = rv.run_blender(glb[:-4] + ".bvh", d, glb=glb, hook=after)
            key = f"{os.path.basename(os.path.normpath(run))}_{case}"
            report[key] = r
            print(key, json.dumps({k: v for k, v in r.items() if not k.startswith("analyze")},
                                  ensure_ascii=False, default=str))
            print(r["analyze_before"])
            print("--- after\n" + r["analyze_after"])
    with open(os.path.join(out, "report.json"), "w") as fh:
        json.dump(report, fh, indent=1, ensure_ascii=False, default=str)
    print("DONE")


if __name__ == "__main__":
    main()
