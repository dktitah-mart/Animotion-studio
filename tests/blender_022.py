"""0.22 checks in Blender: start, stop and turn on a rig.
Run: python tests/blender_022.py (bpy module) or blender -b --python ...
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

PTS = ("hips", "chest", "head", "hand_L", "hand_R", "foot_L", "foot_R")


def W(a, b):
    return np.array(a.matrix_world @ a.pose.bones[b].head)


def pose(a, m, f):
    bpy.context.scene.frame_set(f)
    h = W(a, m["hips"])
    return {k: W(a, m[k]) - h for k in PTS}, h[2]


def main():
    if not os.path.exists(MODEL):
        print("SKIP: no model", MODEL)
        return
    # the walk's first frame, in place, on this rig
    a, m = load()
    api.walk(a.name)
    w1, zw = pose(a, m, 1)
    out = {}
    for kind, ang in (("start", 0), ("stop", 0), ("turn", 90)):
        # in place (root motion and heading taken out): the joining frames are the walk's
        # first frame, relative to the hips
        a, m = load()
        o = api.walk_transition(a.name, kind=kind, angle=ang)
        d = o["doc"]
        F = d["frame_range"][1]
        joins = {"start": [F], "stop": [1], "turn": [1, F]}[kind]
        for f in joins:
            p, z = pose(a, m, f)
            err = max(np.linalg.norm(p[k] - w1[k]) for k in PTS)
            assert err < 0.012 and abs(z - zw) < 0.004, (kind, f, err, z, zw)
        # travelling: the feet stay put while flat on the ground
        a, m = load()
        sc = bpy.context.scene
        o = api.walk_transition(a.name, kind=kind, angle=ang, in_place=False)
        d = o["doc"]
        worst = 0.0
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
                    worst = max(worst, slide)
                    assert slide < 0.05, (kind, s, r0, r1, slide)
        out[kind] = (F, round(worst, 3))
    print("PASS blender_022", out)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
