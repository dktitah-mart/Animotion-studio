"""0.28 checks in Blender: stances and strikes stand on raised hips (hip_drop 0) with soft
knees (the guard crouches, at ease the two knees are never locked together); stairs keep
the foot on its step; the liveliness sliders (live=) change the motion without breaking
the foot contact or locking the knee.
Run: python tests/blender_028.py (bpy module) or blender -b --python ...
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


def main():
    if not os.path.exists(MODEL):
        print("SKIP: no model", MODEL)
        return
    a, m = load()
    W = a.matrix_world
    sc = bpy.context.scene

    def knee(s):
        t, c, f = (a.pose.bones[m[r + s]] for r in ("thigh_", "shin_", "foot_"))
        u = ((W @ c.head) - (W @ t.head)).normalized()
        v = ((W @ f.head) - (W @ c.head)).normalized()
        return math.degrees(math.acos(max(-1.0, min(1.0, u.dot(v)))))

    def run(fn, **kw):
        if a.animation_data:
            a.animation_data.action = None
        return fn(a.name, **kw)["doc"]

    def frames(d, end=None):
        r0, r1 = d["frame_range"]
        return range(r0, (end or r1) + 1)

    out = {}
    # stances: soft knees
    for style in ("ease", "guard"):
        d = run(api.breathing_stance, style=style)
        assert d["rig"]["hip_drop"] == 0.0 and d.get("spine_rest"), style
        ks = []
        for f in frames(d):
            sc.frame_set(f)
            ks.append((knee("L"), knee("R")))
        ks = np.array(ks)
        if style == "guard":
            assert ks.min() > 10.0, (style, ks.min(0))             # a crouch, no straight leg
        else:
            assert ks.max(1).min() > 8.0, (style, ks.max(1).min())  # never both locked
        out[style] = [round(float(x)) for x in ks.min(0)]
    # strikes: the knees stay bent to the end of the recovery
    for kind in ("thrust", "shield_bash"):
        if a.animation_data:
            a.animation_data.action = None
        d = api.strike(kind, frame=1, armature=a.name)["doc"]
        assert d["rig"]["hip_drop"] == 0.0, kind
        sc.frame_set(d["frame_range"][1])
        kn = (knee("L"), knee("R"))
        assert min(kn) > 5.0, (kind, kn)
        out[kind] = [round(x) for x in kn]

    # walking: foot on its key and the knee not locked, with stairs and with live sliders
    def walk_check(tag, **kw):
        d = run(api.walk, **kw)
        keys = {k["frame"]: k for k in d["keys"]}
        err, kmin = [], 180.0
        for f in frames(d):
            sc.frame_set(f)
            kmin = min(kmin, knee("L"), knee("R"))
            k = keys.get(f)
            if k and "foot_L" in k["p"]:
                err.append(float(np.linalg.norm(np.array(W @ a.pose.bones[m["foot_L"]].head)
                                                - np.array(k["p"]["foot_L"]))))
        out[tag] = (round(max(err) * 100, 2), round(kmin))
        return max(err), kmin

    for st in ("up", "down"):
        e, _ = walk_check("stairs_" + st, stairs=st)
        assert e < 0.015, (st, e)
    for tag, lv in (("live2", 2.0), ("live05", 0.5), ("arms2", {"arms": 2.0})):
        e, k = walk_check(tag, live=lv)
        assert e < 0.01 and k > 3.0, (tag, e, k)
    print("PASS blender_028", out)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
