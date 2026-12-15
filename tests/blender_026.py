"""0.26 checks in Blender: walking, the standing knee nearly straightens at mid-stance on the
rig (no crouched walk), bends some at the loading and a lot in the swing, never locks; the
starts, stops, turns and slopes stand on straighter legs too.
Run: python tests/blender_026.py (bpy module) or blender -b --python ...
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


def knee(a, m, s):
    W = a.matrix_world
    t, c, f = (a.pose.bones[m[n + "_" + s]] for n in ("thigh", "shin", "foot"))
    u = ((W @ c.head) - (W @ t.head)).normalized()
    v = ((W @ f.head) - (W @ c.head)).normalized()
    return math.degrees(math.acos(max(-1.0, min(1.0, u.dot(v)))))


def knees(a, m, d):
    sc = bpy.context.scene
    st, sw = [], []
    on = {s: set() for s in "LR"}
    for s in "LR":
        for r in d["contacts"]["foot_" + s]:
            on[s].update(range(r[0], r[1] + 1))
    for f in range(d["frame_range"][0], d["frame_range"][1]):
        sc.frame_set(f)
        for s in "LR":
            (st if f in on[s] else sw).append(knee(a, m, s))
    return np.array(st), np.array(sw)


def main():
    if not os.path.exists(MODEL):
        print("SKIP: no model", MODEL)
        return
    a, m = load()
    out = {}
    cases = {"walk": lambda: api.walk(a.name, gait="walk"),
             "brisk": lambda: api.walk(a.name, gait="brisk"),
             "slope+12": lambda: api.walk(a.name, slope=12),
             "start": lambda: api.walk_transition(a.name, kind="start"),
             "stop": lambda: api.walk_transition(a.name, kind="stop"),
             "turn": lambda: api.walk_transition(a.name, kind="turn")}
    for name, fn in cases.items():
        if a.animation_data:
            a.animation_data.action = None
        st, sw = knees(a, m, fn()["doc"])
        out[name] = (round(float(st.min()), 1), round(float(np.median(st)), 1), round(float(sw.max()), 1))
        assert st.min() > 3.0, (name, st.min())            # the knee never locks
        assert st.min() < 16.0, (name, st.min())           # it nearly straightens (was 45-52)
        assert np.median(st) < 30.0, (name, np.median(st))
        if name in ("walk", "brisk"):
            assert st.min() < 10.0, (name, st.min())
            assert sw.max() > 50.0, (name, sw.max())        # the swing knee folds
    print("PASS blender_026", out)


main()
sys.stdout.flush()
os._exit(0)
