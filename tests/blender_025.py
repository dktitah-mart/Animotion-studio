"""0.25 checks in Blender: the foot rolls heel to toe on the rig (heel strike, flat foot,
heel rise with the toes bent and down on the floor), the pelvis rises and falls and lists.
Run: python tests/blender_025.py (bpy module) or blender -b --python ...
Needs a humanoid GLB: CL_TEST_MODEL, else test_assets/models/mh_gaul_body.glb."""
import math
import os
import sys

import bpy

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from cascadeur_lite import api  # noqa: E402
from blender_015 import MODEL, load  # noqa: E402


def pitch(v):
    return math.degrees(math.atan2(v[2], math.hypot(v[0], v[1])))


def main():
    if not os.path.exists(MODEL):
        print("SKIP: no model", MODEL)
        return
    a, m = load()
    out = {}
    for g in ("walk", "jog"):
        if a.animation_data:
            a.animation_data.action = None
        d = api.walk(a.name, in_place=True, cycles=1, gait=g)["doc"]
        W = a.matrix_world
        ft = a.pose.bones[m["foot_L"]]
        if not ft.children:
            print("SKIP: no toe bone")
            return
        toe = ft.children[0]
        rest = pitch((W @ toe.bone.head_local) - (W @ ft.bone.head_local))
        sc = bpy.context.scene
        zs, fps_, lists, tip_low = [], [], [], 1.0
        for f in range(d["frame_range"][0], d["frame_range"][1] + 1):
            sc.frame_set(f)
            fps_.append(pitch((W @ toe.head) - (W @ ft.head)) - rest)
            zs.append((W @ a.pose.bones[m["hips"]].head)[2])
            lt = W @ a.pose.bones[m["thigh_L"]].head
            rt = W @ a.pose.bones[m["thigh_R"]].head
            lists.append(math.degrees(math.atan2((lt - rt)[2], (lt - rt).length)))
            if (W @ toe.head)[2] < 0.06:      # toe joint down: the toe tip stays on the floor
                tip_low = min(tip_low, (W @ toe.tail)[2])
        bob = max(zs) - min(zs)
        heel_up, toe_up = -min(fps_), max(fps_)
        out[g] = (round(bob * 100, 1), round(max(lists) - min(lists), 1), round(heel_up), round(toe_up))
        assert bob > 0.03, (g, bob)
        assert max(lists) - min(lists) > 8.0, (g, lists)
        assert heel_up > 30.0, (g, heel_up)              # the heel rises over the bent toes
        assert tip_low > -0.006, (g, tip_low)            # the toes do not dig into the floor
        if g == "walk":
            assert toe_up > 17.0, toe_up                 # heel strike
    print("PASS blender_025", out)


main()
sys.stdout.flush()
os._exit(0)
