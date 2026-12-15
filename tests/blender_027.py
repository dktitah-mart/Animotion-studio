"""0.27 checks in Blender: walking, the upper arm swings further behind the trunk than in
front; the elbow never locks straight and bends without a jump; the shoulders turn against
the pelvis (right shoulder forward with the left foot); the spine and neck keep the rig's own rest curve (no hump over a hollow back); the
head nods a little with the step instead of staying locked.
Run: python tests/blender_027.py (bpy module) or blender -b --python ...
Needs a humanoid GLB: CL_TEST_MODEL, else test_assets/models/mh_gaul_body.glb."""
import math
import os
import sys

import bpy
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from cascadeur_lite import api  # noqa: E402
from blender_015 import MODEL, load  # noqa: E402


def pitch_up(v):            # an upward bone, degrees from vertical, + forward (-Y)
    return math.degrees(math.atan2(-v[1], v[2]))


def pitch_down(v):          # a downward bone, + forward
    return math.degrees(math.atan2(-v[1], -v[2]))


def main():
    if not os.path.exists(MODEL):
        print("SKIP: no model", MODEL)
        return
    a, m = load()
    W = a.matrix_world
    sc = bpy.context.scene
    rest = {r: pitch_up((W @ a.data.bones[m[r]].tail_local) - (W @ a.data.bones[m[r]].head_local))
            for r in ("spine", "chest", "neck")}
    out = {}
    for gait in ("walk", "brisk"):
        if a.animation_data:
            a.animation_data.action = None
        d = api.walk(a.name, gait=gait)["doc"]
        hb = a.pose.bones[m["head"]]
        R0 = (W @ hb.bone.matrix_local).to_quaternion().inverted()
        ua, sp, hp, el, tw = [], {r: [] for r in rest}, [], {"L": [], "R": []}, []
        for f in range(d["frame_range"][0], d["frame_range"][1]):
            sc.frame_set(f)
            for s in "LR":
                ua.append(pitch_down((W @ a.pose.bones[m["forearm_" + s]].head)
                                     - (W @ a.pose.bones[m["upper_arm_" + s]].head)))
            for s in "LR":
                u = (W @ a.pose.bones[m["forearm_" + s]].head) - (W @ a.pose.bones[m["upper_arm_" + s]].head)
                v = (W @ a.pose.bones[m["hand_" + s]].head) - (W @ a.pose.bones[m["forearm_" + s]].head)
                el[s].append(math.degrees(u.angle(v)))
            fl, fr = ((W @ a.pose.bones[m["foot_" + s]].head)[1] for s in "LR")
            sl, sr = ((W @ a.pose.bones[m["upper_arm_" + s]].head)[1] for s in "LR")
            tw.append((fr - fl, sl - sr))
            for r in rest:
                pb = a.pose.bones[m[r]]
                sp[r].append(pitch_up((W @ pb.tail) - (W @ pb.head)) - rest[r])
            hp.append(math.degrees(((W @ hb.matrix).to_quaternion() @ R0).to_euler("XYZ").x))
        ua = np.array(ua)
        dev = {r: round(float(np.mean(v)), 1) for r, v in sp.items()}
        emin = min(min(v) for v in el.values())
        estep = max(float(np.max(np.abs(np.diff(v)))) for v in el.values())
        tw = np.array(tw)
        out[gait] = (round(float(ua.min()), 1), round(float(ua.max()), 1), dev,
                     round(float(max(hp) - min(hp)), 1), round(emin, 1), round(estep, 1),
                     round(float(np.corrcoef(tw[:, 0], tw[:, 1])[0, 1]), 2))
        assert ua.min() < -24.0, (gait, ua.min())                 # the arm goes well behind
        assert emin > 12.0 and estep < 9.0, (gait, emin, estep)   # no lock, no click
        assert np.corrcoef(tw[:, 0], tw[:, 1])[0, 1] > 0.8        # right shoulder with left foot
        assert 3.0 < ua.max() < -ua.min(), (gait, ua.max())       # less in front than behind
        # the lower back keeps its rest pitch (0.26: tipped 11 deg forward under an upright
        # chest); the chest and neck stay near theirs (the walk's lean is a few degrees)
        assert abs(dev["spine"]) < 6.0, (gait, dev)
        assert abs(dev["chest"]) < 8.0 and abs(dev["neck"]) < 10.0, (gait, dev)
        assert 1.0 < max(hp) - min(hp) < 6.0, (gait, max(hp) - min(hp))   # a nod, not a shake
    print("PASS blender_027", out)


main()
sys.stdout.flush()
os._exit(0)
