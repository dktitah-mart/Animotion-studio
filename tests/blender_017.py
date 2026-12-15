"""0.17 checks in Blender: the walk cycle and the breathing stances on a rig.
Run: python tests/blender_017.py (bpy module) or blender -b --python ...
Needs a humanoid GLB: CL_TEST_MODEL, else test_assets/models/mh_gaul_body.glb."""
import os
import sys

import bpy
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from cascadeur_lite import api  # noqa: E402
from blender_015 import MODEL, load  # noqa: E402


def W(a, b):
    return np.array(a.matrix_world @ a.pose.bones[b].head)


def main():
    if not os.path.exists(MODEL):
        print("SKIP: no model", MODEL)
        return
    # 1. walking forward: each foot keeps its heel or its ball in place while it stands
    a, m = load()
    sc = bpy.context.scene
    o = api.walk(a.name, in_place=False, cycles=2)
    d = o["doc"]
    for s in "LR":
        pb = a.pose.bones[m["foot_" + s]]
        for r0, r1 in d["contacts"]["foot_" + s]:
            if r1 - r0 < 8:
                continue
            for pick in ("head", "tail"):
                pts = []
                for f in range(r0, r1 + 1):
                    sc.frame_set(f)
                    pts.append(np.array(a.matrix_world @ getattr(pb, pick)))
                pts = np.array(pts)
                low = pts[pts[:, 2] < pts[:, 2].min() + 0.01]
                if len(low) > 2:
                    slide = float(np.linalg.norm(low.max(0)[:2] - low.min(0)[:2]))
                    assert slide < 0.05, (s, r0, r1, pick, slide)
    sc.frame_set(1)
    y0 = W(a, m["hips"])[1]
    sc.frame_set(d["frame_range"][1])
    y1 = W(a, m["hips"])[1]
    assert abs((y0 - y1) - 2 * 2 * d["walk"]["step_m"]) < 0.1, (y0, y1)
    # 2. in place: the clip loops (the last frame is the first)
    a, m = load()
    sc = bpy.context.scene
    o = api.walk(a.name, in_place=True)
    n = o["doc"]["frame_range"][1]
    sc.frame_set(1)
    p1 = {k: W(a, m[k]) for k in ("hips", "head", "hand_L", "foot_R")}
    sc.frame_set(n)
    for k, v in p1.items():
        assert np.linalg.norm(W(a, m[k]) - v) < 0.01, k
    # 3. the stances breathe (the shoulders rise against the hips) and loop
    for st in ("ease", "guard"):
        a, m = load()
        sc = bpy.context.scene
        o = api.breathing_stance(a.name, style=st)
        n = o["doc"]["frame_range"][1]
        zs = []
        for f in range(1, n + 1, 3):
            sc.frame_set(f)
            zs.append(W(a, m["upper_arm_L"])[2] - W(a, m["hips"])[2])
        assert np.ptp(zs) > 0.008, (st, np.ptp(zs))       # the shoulders rise on the breath
        sc.frame_set(1)
        h1 = W(a, m["head"])
        sc.frame_set(n)
        assert np.linalg.norm(W(a, m["head"]) - h1) < 0.005, st
    print("PASS blender_017")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
