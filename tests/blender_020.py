"""0.20 checks in Blender: follow-through and baked props on a rig.
Run: python tests/blender_020.py (bpy module) or blender -b --python ...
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
    a, m = load()
    sc = bpy.context.scene
    o = api.walk(a.name, in_place=True, load="battle", overlap=1.0, props=True)
    n = o["doc"]["frame_range"][1]
    assert set(o["props"]) == {"shield", "scabbard"}, o["props"]
    sh, sb = bpy.data.objects[o["props"]["shield"]], bpy.data.objects[o["props"]["scabbard"]]
    for f in range(1, n + 1, 4):
        sc.frame_set(f)
        # the shield grip stays in the left hand, the scabbard on the right hip
        assert np.linalg.norm(np.array(sh.matrix_world.translation) - W(a, m["hand_L"])) < 0.1, f
        rel = np.array(sb.matrix_world.translation) - W(a, m["hips"])
        assert np.linalg.norm(rel) < 0.3, (f, rel)
    # the clip and the props loop
    sc.frame_set(1)
    p1 = W(a, m["head"]), np.array(sb.matrix_world.to_quaternion())
    sc.frame_set(n)
    assert np.linalg.norm(W(a, m["head"]) - p1[0]) < 0.01
    q = np.array(sb.matrix_world.to_quaternion())
    assert min(np.abs(q - p1[1]).max(), np.abs(q + p1[1]).max()) < 0.01
    print("PASS blender_020")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
