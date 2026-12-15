"""0.16 checks in Blender: foot locking on the armature, a stitched combo and a warped strike
imported onto it. Run: python tests/blender_016.py (bpy module) or blender -b --python ...
Needs a humanoid GLB: CL_TEST_MODEL, else test_assets/models/mh_gaul_body.glb."""
import json
import os
import sys

import bpy

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from cascadeur_lite import api  # noqa: E402
from blender_015 import MODEL, load  # noqa: E402

EX = os.path.join(ROOT, "cascadeur_lite", "examples")


def tmpl(k):
    return json.load(open(os.path.join(EX, "strike_%s.json" % k)))


def feet_z(a, m, f):
    bpy.context.scene.frame_set(f)
    return {s: (a.matrix_world @ a.pose.bones[m["foot_" + s]].head).z for s in "LR"}


def main():
    if not os.path.exists(MODEL):
        print("SKIP: no model", MODEL)
        return
    # 1. a guard keyed on two frames only: fix used to add the hips shift up frame after
    #    frame (1.1 m by frame 15); now it stays the size of the floor lift
    a, m = load()
    sc = bpy.context.scene
    for f in (1, 30):
        api.pose_from_library(None, "guard", f, armature=a.name)
    sc.frame_start, sc.frame_end = 1, 30
    sc.frame_set(15)
    h0 = (a.matrix_world @ a.pose.bones[m["hips"]].head).z
    r = api.lock_feet(a.name)
    sc.frame_set(15)
    h1 = (a.matrix_world @ a.pose.bones[m["hips"]].head).z
    print("sparse guard: hips", round(h0, 3), "->", round(h1, 3), "slide", r["slide_after_m"])
    assert abs(h1 - h0) < 0.15, (h0, h1)
    # 2. the living guard (core/stance.py) after lock_feet: feet stay put, nothing explodes
    a, m = load()
    sc = bpy.context.scene
    api.combat_idle(a.name, frames=(1, 60))
    sc.frame_start, sc.frame_end = 1, 60
    z0 = feet_z(a, m, 30)
    r = api.lock_feet(a.name)
    z1 = feet_z(a, m, 30)
    print("lock_feet", {k: v for k, v in r.items() if k != "contacts"},
          "feet z", {k: round(v, 3) for k, v in z0.items()}, "->", {k: round(v, 3) for k, v in z1.items()})
    assert max(r["slide_after_m"].values()) < 0.01, r
    assert all(abs(z1[k] - z0[k]) < 0.03 for k in z0), (z0, z1)
    # 3. stitched combo thrust -> cut -> bash onto the armature
    a, m = load()
    s = api.stitch([tmpl("thrust"), tmpl("cut"), tmpl("shield_bash")], armature=a.name)
    print("stitch joins", [(j["exit"], j["entry"], round(j["cost"], 3), len(j["steps"])) for j in s["joins"]],
          "lock", s["lock"]["hips_drop_m"])
    assert len(s["joins"]) == 2
    # 4. warped strike at 1.4 m, 30 degrees to the side
    a, m = load()
    w = api.warp_strike(tmpl("thrust"), distance=1.4, angle_deg=30, armature=a.name)
    print("warp", {k: v for k, v in w["report"].items()})
    assert w["report"]["hips_drop_m"] < 0.08
    print("PASS blender_016")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
