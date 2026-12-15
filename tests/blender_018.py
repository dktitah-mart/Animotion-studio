"""0.18 checks in Blender: walks and a stance under a carried load on a rig.
Run: python tests/blender_018.py (bpy module) or blender -b --python ...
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


def lean_and_height(kit):
    a, m = load()
    sc = bpy.context.scene
    o = api.walk(a.name, in_place=True, load=kit)
    n = o["doc"]["frame_range"][1]
    dy, hz, hand = [], [], []
    for f in range(1, n + 1, 2):
        sc.frame_set(f)
        dy.append(W(a, m["head"])[1] - W(a, m["hips"])[1])
        hz.append(W(a, m["hips"])[2])
        hand.append(W(a, m["hand_L"]) - W(a, m["chest"]))
    sc.frame_set(1)
    p1 = W(a, m["foot_R"])
    sc.frame_set(n)
    assert np.linalg.norm(W(a, m["foot_R"]) - p1) < 0.01, kit      # still loops
    return float(np.mean(dy)), float(np.mean(hz)), np.ptp(np.array(hand)[:, 1])


def main():
    if not os.path.exists(MODEL):
        print("SKIP: no model", MODEL)
        return
    l0, h0, s0 = lean_and_height(None)
    lb, hb, sb = lean_and_height("battle")
    lm, hm, _ = lean_and_height("march")
    # head goes forward of the hips (-Y) and the hips ride lower as the load grows
    assert lb < l0 and lm < lb - 0.03, (l0, lb, lm)
    assert hb < h0 - 0.01 and hm < hb, (h0, hb, hm)
    # the shield hand no longer swings
    assert sb < 0.5 * s0, (s0, sb)
    # travelling with the battle kit: standing feet do not skate
    a, m = load()
    sc = bpy.context.scene
    o = api.walk(a.name, in_place=False, cycles=2, load="battle")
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
    # out of breath in the battle kit: the stance loops and the shoulders heave
    a, m = load()
    sc = bpy.context.scene
    o = api.breathing_stance(a.name, style="ease", load="battle", exertion=1.0)
    n = o["doc"]["frame_range"][1]
    zs = []
    for f in range(1, n + 1, 2):
        sc.frame_set(f)
        zs.append(W(a, m["upper_arm_L"])[2] - W(a, m["hips"])[2])
    assert np.ptp(zs) > 0.012, np.ptp(zs)
    sc.frame_set(1)
    h1 = W(a, m["head"])
    sc.frame_set(n)
    assert np.linalg.norm(W(a, m["head"]) - h1) < 0.005
    print("PASS blender_018")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
