"""0.24 checks in Blender: the toe joint stays planted at push-off (the rig's own foot),
transitions on slopes, and stances whose knees work.
Run: python tests/blender_024.py (bpy module) or blender -b --python ...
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


def toe_slide(a, m, d, grade=0.0):
    """Worst slide (m) of a toe joint over the frames it is down."""
    sc = bpy.context.scene
    worst = 0.0
    for s in "LR":
        pb = a.pose.bones[m["foot_" + s]]
        if not pb.children:
            return None
        ch = pb.children[0]
        for r0, r1 in d["contacts"]["foot_" + s]:
            if r1 - r0 < 3:
                continue
            pts = []
            for f in range(r0, r1 + 1):
                sc.frame_set(f)
                pts.append(np.array(a.matrix_world @ ch.head))
            pts = np.array(pts)
            h = pts[:, 2] + grade * pts[:, 1]
            # 0.25: from the frame the toe joint is down on: the heel strike is steeper now
            # and the toe joint's last centimetre of landing (an arc about the heel) is not a
            # slide at push-off
            i0 = int(np.argmax(h < h.min() + 0.002))
            pts, h = pts[i0:], h[i0:]
            low = pts[h < h.min() + 0.01]
            worst = max(worst, float(np.linalg.norm(np.ptp(low[:, :2], 0))))
    return worst


def knee(a, m, s):
    W = a.matrix_world
    th, sh, ft = (a.pose.bones[m[n + "_" + s]] for n in ("thigh", "shin", "foot"))
    u = np.array(W @ th.head - W @ sh.head)
    v = np.array(W @ ft.head - W @ sh.head)
    return 180.0 - np.degrees(np.arccos(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v)))


def main():
    if not os.path.exists(MODEL):
        print("SKIP: no model", MODEL)
        return
    out = {}
    a, m = load()
    for g in ("walk", "brisk", "jog"):
        if a.animation_data:
            a.animation_data.action = None
        on = api.walk(a.name, in_place=False, cycles=2, gait=g)
        w_on = toe_slide(a, m, on["doc"])
        if w_on is None:
            print("SKIP toe checks: no toe bone")
            break
        if a.animation_data:
            a.animation_data.action = None
        off = api.walk(a.name, in_place=False, cycles=2, gait=g, foot=None)
        w_off = toe_slide(a, m, off["doc"])
        assert on["doc"]["walk"].get("foot"), g
        assert w_on < 0.012 and (g != "jog" or w_on < w_off + 0.002), (g, w_on, w_off)
        out[g] = (round(w_off * 1000), round(w_on * 1000))
    for kind, ang, sl in (("start", 0, 12), ("stop", 0, -12), ("turn", 180, 12)):
        if a.animation_data:
            a.animation_data.action = None
        o = api.walk_transition(a.name, kind=kind, angle=ang, slope=sl, in_place=False)
        gr = o["doc"]["transition"]["ground"]["grade"]
        w = toe_slide(a, m, o["doc"], gr)
        assert w is None or w < 0.015, (kind, sl, w)
        out[f"{kind}{sl:+d}"] = None if w is None else round(w * 1000)
    sc = bpy.context.scene
    for style, kw in (("ease", {}), ("guard", {}), ("ease", {"load": "march", "exertion": 1.0})):
        rng = {}
        for spg in (0.0, 1.0):
            if a.animation_data:
                a.animation_data.action = None
            o = api.breathing_stance(a.name, style=style, spring=spg, **kw)
            r0, r1 = o["doc"]["frame_range"]
            ks = {"L": [], "R": []}
            for f in range(r0, r1 + 1):
                sc.frame_set(f)
                for s in "LR":
                    ks[s].append(knee(a, m, s))
            rng[spg] = max(np.ptp(ks[s]) for s in "LR")
        # the knees work: several degrees more than the breathing alone
        # (0.28: the guard now stands in a crouch, so its knees travel a little further)
        assert rng[1.0] > rng[0.0] + 2.5 and rng[1.0] < 26.0, (style, rng)
        out[style + ("_tired" if kw else "")] = (round(rng[0.0], 1), round(rng[1.0], 1))
    print("PASS blender_024", out)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
