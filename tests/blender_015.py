"""0.15 checks in Blender: hand and head turns, look_at, the living guard, the ragdoll landing.
Run: blender -b --python tests/blender_015.py   (or the bpy module: python tests/blender_015.py)
Needs a humanoid GLB: CL_TEST_MODEL, else test_assets/models/mh_gaul_body.glb."""
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
import cascadeur_lite as cl  # noqa: E402
from cascadeur_lite import api, animio, mapping  # noqa: E402
from cascadeur_lite.core import strikes  # noqa: E402

MODEL = os.environ.get("CL_TEST_MODEL") or os.path.join(ROOT, "test_assets", "models", "mh_gaul_body.glb")


def load():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        cl.register()
    except ValueError:
        pass
    bpy.context.scene.render.fps = 30
    bpy.ops.import_scene.gltf(filepath=MODEL)
    a = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    if a.animation_data:
        a.animation_data.action = None
    return a, mapping.get_map(a, bpy.data.texts)


def angle_to(a, m, role, ref, want):
    pb = a.pose.bones[m[role]]
    f, _ = animio._orient_refs(a, pb, role, ref)
    got = ((a.matrix_world @ pb.matrix).to_3x3().normalized() @ f)
    return math.degrees(got.angle(Vector(want), 0.0))


def main():
    if not os.path.exists(MODEL):
        print("SKIP: no model", MODEL)
        return
    a, m = load()
    sc = bpy.context.scene
    sc = bpy.context.scene
    # 1. the strike's hand and head turns are met (inside the wrist limit)
    for kind in strikes.KINDS:
        d = api.strike(kind, armature=a.name)["doc"]
        hand = "hand_L" if kind == "shield_bash" else "hand_R"
        errs = []
        for k in d["keys"]:
            sc.frame_set(k["frame"])
            o = k["orient"][hand]
            errs.append(angle_to(a, m, hand, o.get("ref", "fist"), o["fwd"]))
            assert angle_to(a, m, "head", "fist", k["orient"]["head"]["fwd"]) < 2.0
        assert float(np.median(errs)) < 2.0, (kind, max(errs))
        print("orient", kind, "median", round(float(np.median(errs)), 2), "max", round(max(errs), 1))
    # 2. look_at: lags, then holds at the neck limit
    a, m = load()
    sc = bpy.context.scene
    api.combat_idle(a.name, frames=(1, 40))
    res = api.look_at([3.0, -0.5, 1.6], armature=a.name, frames=(1, 40), delay=3.0)
    sc.frame_set(1)
    first = angle_to(a, m, "head", "fist", (1, 0, 0))
    sc.frame_set(30)
    late = angle_to(a, m, "head", "fist", (1, 0, 0))
    assert late < 45 and res["clamped"], (first, late)
    print("look_at", round(first, 1), "->", round(late, 1), "clamped", len(res["clamped"]))
    # 3. living guard: both feet on the floor every frame, the body moves
    a, m = load()
    sc = bpy.context.scene
    ci = api.combat_idle(a.name, frames=(1, 60), attacker=strikes.make_strike("thrust"))
    hz = []
    for f in range(1, 61):
        sc.frame_set(f)
        for s in "LR":
            pb = a.pose.bones[m["foot_" + s]]
            toe = [c for c in pb.children if "toe" in c.name.lower()]
            tip = (a.matrix_world @ (toe[0].tail if toe else pb.tail)).z
            assert tip < 0.02, (f, s, tip)
        hz.append((a.matrix_world @ a.pose.bones[m["hips"]].head).z)
    assert max(hz) - min(hz) > 0.01
    print("combat_idle ok", ci["note"])
    # 4. ragdoll landing: no jolt at the hand-off, it comes to rest on the floor
    a, m = load()
    sc = bpy.context.scene
    d = strikes.make_strike("thrust")
    api.combat_idle(a.name, frames=(1, 70), attacker=d)
    api.hit_reaction(d, victim=a.name, mode="fall")
    r = api.ragdoll_fall(a.name, settle=1.6)
    assert r["max_jump_deg"] < 60, r
    sc.frame_set(r["end"])
    hips = a.matrix_world @ a.pose.bones[m["hips"]].head
    assert hips.z < 0.3, hips
    assert not any(o.name.startswith("CL_rd") for o in bpy.data.objects)
    print("ragdoll", r)
    print("PASS blender_015")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
