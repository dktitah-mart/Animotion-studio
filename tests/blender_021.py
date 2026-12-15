"""0.21 checks in Blender: brisk walk and jog by the Froude number on a rig.
Run: python tests/blender_021.py (bpy module) or blender -b --python ...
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
    speeds = {}
    for g in ("brisk", "jog"):
        # travelling: the foot does not skate while it is flat on the ground
        a, m = load()
        sc = bpy.context.scene
        o = api.walk(a.name, in_place=False, cycles=2, gait=g)
        d = o["doc"]
        speeds[g] = o["speed_mps"]
        on = {s: {f for r0, r1 in d["contacts"]["foot_" + s] for f in range(r0, r1 + 1)} for s in "LR"}
        air = [f for f in range(1, d["frame_range"][1]) if f not in on["L"] and f not in on["R"]]
        assert bool(air) == (g == "jog"), (g, air)
        for s in "LR":
            pb = a.pose.bones[m["foot_" + s]]
            for r0, r1 in d["contacts"]["foot_" + s]:
                if r1 - r0 < 5:
                    continue
                pts = []
                for f in range(r0, r1 + 1):
                    sc.frame_set(f)
                    pts.append(np.array(a.matrix_world @ pb.head))
                pts = np.array(pts)
                low = pts[pts[:, 2] < pts[:, 2].min() + 0.01]
                if len(low) > 2:
                    slide = float(np.linalg.norm(low.max(0)[:2] - low.min(0)[:2]))
                    assert slide < 0.05, (g, s, r0, r1, slide)
        # in place: the clip loops
        a, m = load()
        sc = bpy.context.scene
        o = api.walk(a.name, in_place=True, gait=g)
        n = o["doc"]["frame_range"][1]
        sc.frame_set(1)
        p1 = {k: W(a, m[k]) for k in ("hips", "head", "hand_R", "foot_L")}
        sc.frame_set(n)
        for k, v in p1.items():
            assert np.linalg.norm(W(a, m[k]) - v) < 0.01, (g, k)
    assert 1.3 < speeds["brisk"] < speeds["jog"], speeds
    print("PASS blender_021", speeds)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
