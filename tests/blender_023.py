"""0.23 checks in Blender: slopes and stairs on a rig.
Run: python tests/blender_023.py (bpy module) or blender -b --python ...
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
    out = {}
    for kw in ({"slope": 12}, {"slope": -12}, {"stairs": "up"}, {"stairs": "down"}):
        tag = "_".join(str(v) for v in kw.values())
        # travelling: the feet hold still while flat; on stairs, each step is one rise higher
        a, m = load()
        sc = bpy.context.scene
        o = api.walk(a.name, in_place=False, cycles=2, **kw)
        d = o["doc"]
        gr = d["walk"]["ground"]
        worst, lows = 0.0, []
        for s in "LR":
            pb = a.pose.bones[m["foot_" + s]]
            for r0, r1 in d["contacts"]["foot_" + s]:
                if r1 - r0 < 5 or r0 == 1:   # (the step already under way at frame 1: its push-off)
                    continue
                pts = []
                for f in range(r0, r1 + 1):
                    sc.frame_set(f)
                    pts.append(np.array(a.matrix_world @ pb.head))
                pts = np.array(pts)
                mid = pts[len(pts) // 3: 2 * len(pts) // 3]
                slide = float(np.linalg.norm(mid.max(0)[:2] - mid.min(0)[:2]))
                worst = max(worst, slide)
                assert slide < 0.03, (tag, s, r0, r1, slide)
                lows.append((float(mid[:, 1].mean()), float(mid[:, 2].mean())))
        lows.sort(key=lambda t: -t[0])               # in walking order (-Y)
        dz = np.diff([z for _, z in lows])
        if "stairs" in kw:
            assert np.allclose(dz, gr["rise_signed"], atol=0.01), (tag, dz, gr)
        else:
            # the flat feet lie on one plane of that grade (a line fit, height against -y)
            fit = np.polyfit([-y for y, _ in lows], [z for _, z in lows], 1)[0]
            assert abs(fit - gr["grade"]) < 0.02, (tag, fit, gr["grade"], lows)
        # in place: the clip loops
        a, m = load()
        sc = bpy.context.scene
        o = api.walk(a.name, **kw)
        n = o["doc"]["frame_range"][1]
        sc.frame_set(1)
        p1 = {k: W(a, m[k]) for k in ("hips", "head", "hand_R", "foot_L")}
        sc.frame_set(n)
        for k, v in p1.items():
            assert np.linalg.norm(W(a, m[k]) - v) < 0.01, (tag, k)
        out[tag] = (o["speed_mps"], round(worst, 3))
    print("PASS blender_023", out)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
