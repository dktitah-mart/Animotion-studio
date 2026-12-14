"""Check the add-on on real clips from the RomeVsPunic repo (read only).

    python tests/romevspunic_ragdoll.py REPO_DIR [out_dir] [clip ...]

The repo's tools/ragdoll/out/*.npz are ragdoll falls written in Kimodo's
NPZ layout (SOMA77, Y up, metres, 30 fps). Note: in these files
local_rot_mats holds the WORLD rotations (sim.py writes G twice) and
foot_contacts has 6 columns in the order LeftToeBase, RightToeBase,
LeftFoot, RightFoot, 0, 0, not Kimodo's left-half/right-half order.

For each clip: NPZ -> SOMA BVH (local = parent^T @ child, cm) + a 4-column
contacts NPZ (L heel, L toe, R heel, R toe) next to it; then in Blender:
Import Kimodo BVH (SOMA names, NPZ contacts), Analyze, Fix, build the
6-point rig, bake, JSON out (every frame and auto keys) and back.
Nothing is written into the repo.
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
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# the folder that holds cascadeur_lite: tests/.. in the source tree, or ../.. when this
# file ships inside the add-on as cascadeur_lite/tools/
ADDON_PARENT = os.path.dirname(HERE) if os.path.isdir(os.path.join(os.path.dirname(HERE), "cascadeur_lite")) \
    else os.path.dirname(os.path.dirname(HERE))
import make_kimodo_clip as mk  # noqa: E402  (SOMA77 hierarchy, BVH writer)

NAMES = [n for n, _, _ in mk.J]
PARENT = [NAMES.index(p) if p else -1 for _, p, _ in mk.J]


def euler_zyx(R):
    """R = Rz @ Ry @ Rx -> degrees (z, y, x)."""
    y = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    if abs(R[2, 0]) < 0.9999:
        x = math.atan2(R[2, 1], R[2, 2])
        z = math.atan2(R[1, 0], R[0, 0])
    else:
        x, z = math.atan2(-R[1, 2], R[1, 1]), 0.0
    return math.degrees(z), math.degrees(y), math.degrees(x)


def mat_zyx(z, y, x):
    z, y, x = map(math.radians, (z, y, x))
    Rz = np.array([[math.cos(z), -math.sin(z), 0], [math.sin(z), math.cos(z), 0], [0, 0, 1]])
    Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]])
    return Rz @ Ry @ Rx


def npz_to_bvh(npz, out_dir):
    z = np.load(npz)
    G, X = z["global_rot_mats"], z["posed_joints"]
    T = len(G)
    off = np.zeros((77, 3))
    loose = []          # joints that do not move rigidly with their parent (copied end sites)
    for j, p in enumerate(PARENT):
        if p >= 0:
            rel = np.einsum("tji,tj->ti", G[:, p], X[:, j] - X[:, p])   # G_p^T (x_j - x_p)
            if rel.std(0).max() > 0.01:
                loose.append(NAMES[j])
            else:
                off[j] = np.median(rel, 0)
    chain = [NAMES.index(n) for n in ("LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase")]
    rest_h = -off[chain, 1].sum()
    for n in ("LeftToeEnd", "RightToeEnd"):          # copied end sites: give the toe a length
        if n in loose:
            off[NAMES.index(n)] = (0.0, 0.0, 0.05)
    offsets = {n: tuple(100 * off[j]) for j, n in enumerate(NAMES)}
    offsets["Hips"] = (0.0, 100 * rest_h, 0.0)
    rows, fk_err = [], 0.0
    for t in range(T):
        vals = [0, 0, 0, 0, 0, 0] + list(100 * X[t, 0]) + list(euler_zyx(G[t, 0]))
        Gw = [None] * 77
        Gw[0] = mat_zyx(*vals[9:12])
        Pw = [None] * 77
        Pw[0] = X[t, 0]
        for j in range(1, 77):
            p = PARENT[j]
            Lr = G[t, p].T @ G[t, j]
            e = euler_zyx(Lr)
            vals += e
            Gw[j] = Gw[p] @ mat_zyx(*e)
            Pw[j] = Pw[p] + Gw[p] @ off[j]
        ok = [j for j in range(77) if NAMES[j] not in loose]
        fk_err = max(fk_err, float(np.abs(np.array(Pw)[ok] - X[t, ok]).max()))
        rows.append(vals)
    name = os.path.splitext(os.path.basename(npz))[0]
    J_saved = mk.J
    mk.J = [(n, p, offsets[n]) for n, p, _ in J_saved]
    bvh = os.path.join(out_dir, name + ".bvh")
    mk.write_bvh(bvh, rows)
    mk.J = J_saved
    c = z["foot_contacts"].astype(float)
    c4 = np.stack([c[:, 2], c[:, 0], c[:, 3], c[:, 1]], 1)      # L heel, L toe, R heel, R toe
    np.savez(os.path.join(out_dir, name + ".npz"), foot_contacts=c4)
    return bvh, {"frames": T, "fk_error_mm": round(1000 * fk_err, 2),
                 "rest_hips_m": round(float(rest_h), 3), "loose_joints": loose,
                 "contacts_cols_sum": [int(v) for v in c.sum(0)],
                 "hips_start_end_m": [round(float(X[0, 0, 1]), 3), round(float(X[-1, 0, 1]), 3)]}


def run_blender(bvh, out_dir, glb=None, hook=None):
    """bvh: Import Kimodo BVH; or glb=<path>: Import Kimodo GLB (bvh is then only the name)."""
    import bpy
    sys.path.insert(0, ADDON_PARENT)
    import cascadeur_lite as cl
    from cascadeur_lite import api, mapping, rig, solver
    from cascadeur_lite.core import animjson as aj

    bpy.ops.wm.read_factory_settings(use_empty=True)
    cl.register()
    try:
        sc = bpy.context.scene
        if glb:
            imp = api.import_kimodo_glb(glb)
        else:
            imp = None
            assert bpy.ops.cascadeur_lite.import_kimodo(filepath=bvh) == {"FINISHED"}
        ob = bpy.context.active_object
        names = [b.name for b in ob.data.bones]
        m = mapping.get_map(ob, bpy.data.texts)
        res = {"import": imp, "scheme": mapping.detect_scheme(names), "bones": len(names),
               "missing": mapping.missing_for_solver(m),
               "map": {k: m[k] for k in ("hips", "thigh_L", "shin_L", "foot_L", "hand_R", "head") if k in m}}
        s = solver.Settings(sc)
        before = solver.analyze(bpy.context, ob, m, s)
        res["hint_src"] = before.get("hint_src")
        res["analyze_before"] = solver.report_text(before)
        assert bpy.ops.cascadeur_lite.fix() == {"FINISHED"}
        s = solver.Settings(sc)
        after = solver.analyze(bpy.context, ob, m, s)
        g, _, _ = solver.gravity_after(bpy.context, ob, m, s, before["flights"])
        res["analyze_after"] = solver.report_text(after, g)
        k = 100 * before["m_per_bu"]
        res["slide_cm"] = {e: [round(before["slide"][e] * k, 1), round(after["slide"][e] * k, 2)]
                           for e in before["slide"]}

        def heads(frames):
            out = {}
            for f in frames:
                sc.frame_set(f)
                out[f] = {r: (ob.matrix_world @ ob.pose.bones[n].head).copy() for r, n in m.items()}
            return out

        def max_err(h1, h2, roles):
            return max(((h1[f][r] - h2[f][r]).length, f, r) for f in h1 for r in roles)

        mid = (sc.frame_start + sc.frame_end) // 2
        sc.frame_set(mid)
        foot = lambda: (ob.matrix_world @ ob.pose.bones[m["foot_L"]].head).copy()  # noqa: E731
        a0 = foot()
        assert bpy.ops.cascadeur_lite.build_rig() == {"FINISHED"}
        bpy.context.view_layer.update()
        res["rig_pose_shift_mm"] = round(1000 * (foot() - a0).length, 2)
        res["rig_controls"] = sorted(o.name for o in bpy.data.objects if o.name.startswith(rig.PREFIX))
        rig.bake_to_fk(bpy.context, ob, m, sc.frame_start, sc.frame_end)
        frames = list(range(sc.frame_start, sc.frame_end + 1))
        roles = [r for r in ("hips", "chest", "head", "hand_L", "hand_R", "foot_L", "foot_R",
                             "shin_L", "shin_R", "forearm_L", "forearm_R", "upper_arm_L", "upper_arm_R") if r in m]
        res["roundtrip_by_role_cm"] = None
        h0 = heads(frames)
        full = api.export_json(keys="all", path=os.path.join(out_dir, os.path.basename(bvh)[:-4] + "_all.json"))
        auto = api.export_json(keys="auto", tol=0.02, path=os.path.join(out_dir, os.path.basename(bvh)[:-4] + "_auto.json"))
        res["json_keys_all"] = full["info"]["keys"]
        res["json_keys_auto"] = auto["info"]["keys"]
        res["json_auto_curve_err_cm"] = round(100 * (auto["info"].get("max_error_m") or 0), 1)
        res["json_warnings"] = full["info"].get("warnings", [])
        doc = aj.load(full["path"])
        res["json_contacts"] = doc.get("contacts")
        res["json_valid"] = aj.validate(doc) == []
        r1 = api.import_json(full["path"], frames="all")
        h1 = heads(frames)
        e, f, r = max_err(h0, h1, roles)
        res["roundtrip_all_worst_cm"] = [round(100 * e, 2), f, r]
        res["roundtrip_by_role_cm"] = {rr: round(100 * max_err(h0, h1, [rr])[0], 1) for rr in roles}
        res["roundtrip_unreached"] = {k2: round(v["m"], 3) for k2, v in r1["unreached"].items()}
        api.import_json(auto["path"], frames="all")
        h2 = heads(frames)
        e, f, r = max_err(h0, h2, roles)
        res["roundtrip_auto_worst_cm"] = [round(100 * e, 2), f, r]
        if hook is not None:
            res.update(hook(ob, out_dir))
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out_dir, os.path.basename(bvh)[:-4] + ".blend"))
        return res
    finally:
        cl.unregister()


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    repo = argv[0]
    out = argv[1] if len(argv) > 1 else os.path.join(HERE, "..", "demo", "romevspunic")
    clips = argv[2:] or ["v1_base", "v6_twist"]
    os.makedirs(out, exist_ok=True)
    report = {}
    for c in clips:
        bvh, conv = npz_to_bvh(os.path.join(repo, "tools", "ragdoll", "out", c + ".npz"), out)
        print(c, "converted", conv)
        assert conv["fk_error_mm"] < 1.0, conv
        r = run_blender(bvh, out)
        report[c] = {"convert": conv, **r}
        print(json.dumps({k: v for k, v in r.items() if not k.startswith("analyze")}, ensure_ascii=False, default=str))
        print(r["analyze_before"])
        print("--- after\n" + r["analyze_after"])
    with open(os.path.join(out, "report.json"), "w") as fh:
        json.dump(report, fh, indent=1, ensure_ascii=False, default=str)
    print("DONE")


if __name__ == "__main__":
    main()
