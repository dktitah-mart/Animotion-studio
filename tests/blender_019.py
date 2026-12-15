"""0.19 checks in Blender: a walk with step-to-step variation on a rig.
Run: python tests/blender_019.py (bpy module) or blender -b --python ...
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
    # travelling, 4 varied cycles: standing feet do not skate, the steps are not all alike
    a, m = load()
    sc = bpy.context.scene
    o = api.walk(a.name, in_place=False, cycles=4, variation=1.0, seed=3)
    d = o["doc"]
    assert d["frame_range"][1] == 4 * d["walk"]["frames_per_cycle"] + 1
    widths = []
    for s in "LR":
        pb = a.pose.bones[m["foot_" + s]]
        for r0, r1 in d["contacts"]["foot_" + s]:
            if r1 - r0 < 8:
                continue
            pts = []
            for f in range(r0, r1 + 1):
                sc.frame_set(f)
                pts.append(np.array(a.matrix_world @ pb.head))
            pts = np.array(pts)
            low = pts[pts[:, 2] < pts[:, 2].min() + 0.01]
            if len(low) > 2:
                slide = float(np.linalg.norm(low.max(0)[:2] - low.min(0)[:2]))
                assert slide < 0.05, (s, r0, r1, slide)
            if s == "L":
                widths.append(pts[len(pts) // 2][0])
    assert np.ptp(widths) > 0.003, widths
    # in place: the 4-cycle clip loops
    a, m = load()
    sc = bpy.context.scene
    o = api.walk(a.name, in_place=True, cycles=4, variation=1.0, seed=3)
    n = o["doc"]["frame_range"][1]
    sc.frame_set(1)
    p1 = {k: W(a, m[k]) for k in ("hips", "head", "hand_R", "foot_L")}
    sc.frame_set(n)
    for k, v in p1.items():
        assert np.linalg.norm(W(a, m[k]) - v) < 0.01, k
    print("PASS blender_019")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
