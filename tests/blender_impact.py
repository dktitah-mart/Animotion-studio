"""Hit reaction (v0.4) end-to-end in Blender (bpy module or blender -b -P).

    python tests/blender_impact.py [out_dir]

Two copies of the demo rig: "Rig" plays examples/gladius_thrust.json,
"Victim" stands where the blade lands. api.hit_reaction() exports the
victim, computes the impulse, writes the reaction back onto it and adds the
hit-stop to the attacker. Checked for sway, step and fall.
"""

# Blender may crash on its own exit (segfault, code 139) after a test has finished, so the
# exit code would not say whether the test passed. The test runs under this guard instead and
# leaves with 0 (passed) or 1 (failed) before Blender's teardown.
if __name__ == "__main__" and not globals().get("_CL_GUARDED"):
    import os as _os, sys as _sys, traceback as _tb
    _ok = False
    try:
        with open(__file__, encoding="utf-8") as _fh:
            _code = compile(_fh.read(), __file__, "exec")
        exec(_code, {"__name__": "__main__", "__file__": __file__, "_CL_GUARDED": True,
                     "__builtins__": __builtins__})
        _ok = True
    except SystemExit as _e:
        _ok = _e.code in (None, 0)
    except BaseException:
        _tb.print_exc()
    _sys.stdout.flush()
    _sys.stderr.flush()
    _os._exit(0 if _ok else 1)

import importlib.util
import json
import os
import sys

import bpy
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import cascadeur_lite as cl  # noqa: E402
from cascadeur_lite import animio, api, mapping  # noqa: E402
from cascadeur_lite.core import animjson as aj, impact  # noqa: E402

spec = importlib.util.spec_from_file_location("demo", os.path.join(HERE, "blender_demo.py"))
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
OUT = argv[0] if argv else os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
EX = os.path.join(ROOT, "cascadeur_lite", "examples", "gladius_thrust.json")
LIB = os.path.join(ROOT, "cascadeur_lite", "examples", "poses_legionary.json")
registered = [False]


def scene(kind):
    if registered[0]:
        cl.unregister()
    att = demo.build_rig()
    cl.register()
    registered[0] = True
    vic = att.copy()
    vic.data = att.data.copy()
    vic.name = vic.data.name = "Victim"
    bpy.context.scene.collection.objects.link(vic)
    m = mapping.get_map(att, bpy.data.texts)
    L = animio.leg_length(att, m)
    doc = aj.load(EX)
    src = (doc.get("rig") or {}).get("leg_length")
    k = L / src if src else 1.0
    api.import_json(EX, armature="Rig", frames="all")
    stand = impact.place_victim(aj.scale_doc(doc, k), "guard", library=LIB, leg_length=L)
    api.import_json(stand, armature="Victim", frames="all")
    return att, vic


def head_dir(ob, f):
    bpy.context.scene.frame_set(f)
    pb = ob.pose.bones["mixamorig:Head"]
    return (ob.matrix_world @ pb.head).copy(), (ob.matrix_world @ pb.tail).copy()


results = {}
for name, kind, gain in (("sway", "thrust", 1.0), ("step", "bash", 1.6), ("fall", "bash", 3.0)):
    att, vic = scene(kind)
    ev = dict(impact.find_event(aj.load(EX)), kind=kind)
    tmp = os.path.join(OUT, f"attacker_{kind}.json")
    d = aj.load(EX)
    d["events"] = [ev if e.get("type") == "impact" else e for e in d["events"]]
    aj.dump(d, tmp)
    out = api.hit_reaction(tmp, victim="Victim", gain=gain, attacker_armature="Rig",
                           victim_out=os.path.join(OUT, f"victim_{name}.json"),
                           attacker_out=os.path.join(OUT, f"attacker_{name}.json"))
    json.dumps(out)
    info = out["info"]
    rep = out["import"]
    f0, f_end = info["reaction_start"], aj.frame_range(aj.load(out["victim_path"]))[1]
    # hips at the end vs start: moved away from the attacker
    sc = bpy.context.scene
    sc.frame_set(f0)
    h0 = (vic.matrix_world @ vic.pose.bones["mixamorig:Hips"].head).copy()
    sc.frame_set(f_end)
    h1 = (vic.matrix_world @ vic.pose.bones["mixamorig:Hips"].head).copy()
    a0, b0 = head_dir(vic, f0)
    # nothing under the floor during the reaction; legs straight again after a step
    low, low_f, low_b = 9.0, None, None
    for fr in range(f0, f_end + 1):
        sc.frame_set(fr)
        for pb in vic.pose.bones:
            z = (vic.matrix_world @ pb.head).z
            if z < low:
                low, low_f, low_b = z, fr, pb.name.split(":")[-1]
    sc.frame_set(1)
    low_rest = min((vic.matrix_world @ pb.head).z for pb in vic.pose.bones)

    def leg_ext(fr):
        sc.frame_set(fr)
        out = []
        for s_ in "LR":
            side = "Left" if s_ == "L" else "Right"
            up = vic.pose.bones[f"mixamorig:{side}UpLeg"]
            ft = vic.pose.bones[f"mixamorig:{side}Foot"]
            lo = vic.pose.bones[f"mixamorig:{side}Leg"]
            L_ = (lo.head - up.head).length + (ft.head - lo.head).length
            out.append((vic.matrix_world @ ft.head - vic.matrix_world @ up.head).length / L_)
        return round(min(out), 3)
    ext0, ext1 = leg_ext(f0), leg_ext(f_end)
    unreached = {e: round(v["m"], 3) for e, v in rep["unreached"].items()}
    results[name] = dict(mode=info["mode"], impulse_Ns=round(info["impulse_Ns"], 1),
                         dv=round(info["dv_ms"], 2), lean=round(info["lean_peak_deg"], 1),
                         steps=info["steps"], frames=[f0, f_end],
                         hips_moved_m=round((h1 - h0).length, 2), hips_end_z=round(h1.z, 2),
                         unreached=unreached, sc_range=[sc.frame_start, sc.frame_end],
                         lowest_joint_cm=round(low * 100, 1), lowest_frame=low_f, lowest_bone=low_b,
                         lowest_at_frame1_cm=round(low_rest * 100, 1),
                         leg_ext_start=ext0, leg_ext_end=ext1)
    assert info["mode"] == name, (name, info["mode"])
    assert sc.frame_end >= f_end
    if name == "fall":
        assert h1.z < 0.45, h1.z
        # 0.14: the feet keep the order they had across the push at the hit (they were
        # laid on the push's left and right, so a hit from the front crossed them mid-fall)
        W_ = lambda n: vic.matrix_world @ vic.pose.bones["mixamorig:" + n].head
        push = h1 - h0
        push.z = 0.0
        lat = Vector((0.0, 0.0, 1.0)).cross(push.normalized())
        sc.frame_set(f0)
        s0 = (W_("LeftFoot") - W_("RightFoot")).dot(lat)
        crossed = []
        for fr in range(f0, f_end + 1):
            sc.frame_set(fr)
            if (W_("LeftFoot") - W_("RightFoot")).dot(lat) * s0 < 0:
                crossed.append(fr)
        assert not crossed, ("legs crossed in the fall", crossed[:5], len(crossed))
    else:
        assert h1.z > 0.7, h1.z
    assert all(v < 0.12 for e, v in unreached.items() if e.startswith("foot")), unreached
    print(name, results[name])

# 0.12 "add": a flinch on top of the victim's own motion. Frames up to the hit stay exactly
# as they were, the hips and legs never move, the attacker and the victim get the same
# hit-stop by moving keys, and after the flinch the victim is back on its own clip.
att, vic = scene("thrust")
sc = bpy.context.scene
a0, b0 = sc.frame_start, sc.frame_end


def grab(ob, frs):
    out = {}
    for f in frs:
        sc.frame_set(f)
        out[f] = {pb.name: [list(r) for r in (ob.matrix_world @ pb.matrix)] for pb in ob.pose.bones}
    return out


V0, A0 = grab(vic, range(a0, b0 + 1)), grab(att, range(a0, b0 + 1))
d = aj.load(EX)
ev = dict(impact.find_event(d), kind="bash", hitstop=3)
d["events"] = [ev if e.get("type") == "impact" else e for e in d["events"]]
out = api.hit_reaction(d, victim="Victim", gain=2.0, mode="add", attacker_armature="Rig")
info = out["info"]
fi, hs = int(ev["frame"]), info["hitstop"]
t0, t1 = out["victim_frames"]
V1, A1 = grab(vic, range(a0, b0 + hs + 1)), grab(att, range(a0, b0 + hs + 1))
same = lambda x, y: x == y   # noqa: E731
assert hs == 3 and t0 == fi + 3, (hs, t0, fi)
assert all(same(V0[f], V1[f]) and same(A0[f], A1[f]) for f in range(a0, fi + 1)), "pre-hit frames changed"
assert all(same(V0[fi], V1[f]) for f in range(fi + 1, t0 + 1)), "hit-stop does not hold the pose"
assert all(same(A0[f - hs], A1[f]) for f in range(fi + hs + 1, b0 + hs + 1)), "attacker after hit-stop"
legs = [n for n in V0[a0] if any(k in n for k in ("Hips", "UpLeg", "Leg", "Foot", "Toe"))]
for f in range(t0, min(t1, b0 + hs) + 1):
    for n in legs:
        assert max(abs(a - b) for r0, r1 in zip(V0[f - hs][n], V1[f][n]) for a, b in zip(r0, r1)) < 1e-5, (f, n)
for f in range(t1 + 1, b0 + hs + 1):
    for n in V0[a0]:
        assert max(abs(a - b) for r0, r1 in zip(V0[f - hs][n], V1[f][n]) for a, b in zip(r0, r1)) < 1e-5, (f, n)
assert info["lean_peak_deg"] > 2.0, info
results["add"] = {k: info[k] for k in ("mode", "impulse_Ns", "dv_ms", "lean_peak_deg", "hitstop",
                                       "reaction_start", "reaction_end", "bones")}
print("add", results["add"])

# 0.13: shield presets on top of the victim's own motion with a step back, the fall-line
# turn and the pair fit. Frames before the hit stay exact; the step moves both feet by the
# same amount; a planted foot does not slide outside its step window.
att, vic = scene("thrust")
sc = bpy.context.scene
a0, b0 = sc.frame_start, sc.frame_end
fi = int(impact.find_event(aj.load(EX))["frame"])
V0 = grab(vic, range(a0, b0 + 1))
out = api.hit_preset("shield_push_back", armature="Victim", frame=fi, strength=1.5)
info = out["info"]
V1 = grab(vic, range(a0, b0 + 1))
def maxdiff(A, B, f):
    return max(abs(a - b) for n in A[f] for r0, r1 in zip(A[f][n], B[f][n]) for a, b in zip(r0, r1))


bad = [(f, maxdiff(V0, V1, f)) for f in range(a0, fi + 1) if maxdiff(V0, V1, f) > 1e-4]
assert not bad, ("pre-hit frames changed (preset)", bad)
assert info.get("step_m", 0) > 0.05, info
feet = [n for n in V0[a0] if n.endswith("Foot")]
end = min(int(info["step_end"]), b0)
sh = [[V1[end][n][i][3] - V0[end][n][i][3] for i in range(3)] for n in feet]
assert all(abs(sh[0][i] - sh[1][i]) < 0.01 for i in range(2)), ("feet moved apart", sh)
assert abs((sh[0][0] ** 2 + sh[0][1] ** 2) ** 0.5 - info["step_m"]) < 0.02, (sh, info["step_m"])
mv = mapping.get_map(vic, bpy.data.texts)
for role, (w0, w1) in info["step_windows"].items():
    n = mv["foot_" + role if len(role) == 1 else role]
    for f in range(fi + 1, int(w0)):
        drift = sum((V1[f][n][i][3] - V0[f][n][i][3]) ** 2 for i in range(3)) ** 0.5
        assert drift < 0.015, ("planted foot slides", n, f, drift)
results["preset"] = {k: info.get(k) for k in ("preset", "step_m", "step_order", "step_windows",
                                              "hips_held_cm", "push_dir")}
print("preset", results["preset"])

att, vic = scene("thrust")
sc = bpy.context.scene
V0 = grab(vic, range(a0, b0 + 1))
out = api.hit_preset("parry_arm_out", armature="Victim", frame=fi)
V1 = grab(vic, range(a0, b0 + 1))
legs = [n for n in V0[a0] if any(k in n for k in ("Hips", "UpLeg", "Leg", "Foot", "Toe"))]
bad = [(f, maxdiff(V0, V1, f)) for f in range(a0, fi + 1) if maxdiff(V0, V1, f) > 1e-4]
assert not bad, ("pre-hit frames changed (parry)", bad)
for f in range(fi, b0 + 1):
    for n in legs:
        assert max(abs(a - b) for r0, r1 in zip(V0[f][n], V1[f][n]) for a, b in zip(r0, r1)) < 1e-5, (f, n)
arm_moved = max(abs(a - b) for f in range(fi, b0 + 1) for n in V0[a0] if "LeftHand" == n.split(":")[-1]
                for r0, r1 in zip(V0[f][n], V1[f][n]) for a, b in zip(r0, r1))
assert arm_moved > 0.02, arm_moved
print("parry ok, hand moved", round(arm_moved, 3))

fp = api.fit_pair("Rig", "Victim", [{"frame": fi, "point": "hand_R", "target": "head"}])
assert fp["hits"][0]["miss_cm"] - abs(fp["hits"][0]["height_miss_cm"]) < 1.0, fp
results["fit_pair"] = fp
print("fit_pair", fp)

V1 = grab(vic, range(a0, b0 + 1))
tf = api.turn_fall(armature="Victim", yaw=30.0, frame=fi)
V2 = grab(vic, range(a0, b0 + 1))
bad = [(f, maxdiff(V1, V2, f)) for f in range(a0, fi) if maxdiff(V1, V2, f) > 1e-4]
assert not bad, ("turn_fall changed frames before it", bad)
results["turn_fall"] = {k: tf.get(k) for k in ("yaw_deg", "frame", "end")}
print("turn_fall", results["turn_fall"])

# 0.14: fit_pair points without bones: an empty made with add_point, a mesh's nearest
# vertex ("closest") and a point short of the bone's middle ("radius")
ap = api.add_point("Rig", "CL_tip_test", bone="hand_R", local=(0.0, 0.25, 0.0))
assert ap["created"] and bpy.data.objects["CL_tip_test"].parent_bone, ap
assert not api.add_point("Rig", "CL_tip_test")["created"]
fp = api.fit_pair("Rig", "Victim", [{"frame": fi, "point": {"object": "CL_tip_test"},
                                     "target": {"bone": "head", "radius": 0.1}}])
assert fp["hits"][0]["miss_cm"] - abs(fp["hits"][0]["height_miss_cm"]) < 1.0, fp
bpy.ops.mesh.primitive_cube_add(size=0.2)
shield = bpy.context.active_object
shield.name = "CL_shield_test"
mR = mapping.get_map(att, bpy.data.texts)
shield.parent, shield.parent_type, shield.parent_bone = att, "BONE", mR["hand_R"]
bpy.context.view_layer.update()
sc.frame_set(fi)
shield.matrix_world = (att.matrix_world @ att.pose.bones[mR["hand_L"]].matrix)
fp2 = api.fit_pair("Rig", "Victim", [{"frame": fi, "point": {"object": "CL_shield_test", "closest": True},
                                      "target": "chest"}])
assert fp2["hits"][0]["miss_cm"] - abs(fp2["hits"][0]["height_miss_cm"]) < 1.0, fp2
results["points"] = {"empty": fp["hits"][0], "closest": fp2["hits"][0]}
print("points", results["points"])

# 0.15: blade_block: a blade that would go through a shield stops on its face; the arm is
# moved by IK only around the contact, frames before it stay, after it the arm eases back
from mathutils import Matrix as _M, Vector as _V
hb = att.pose.bones[mR["hand_R"]]
sc.frame_set(fi)
Mh = att.matrix_world @ hb.matrix
bpy.ops.mesh.primitive_cube_add(size=1)
blade = bpy.context.active_object
blade.name = "CL_blade_test"
blade.matrix_world = Mh @ _M.Translation((0, 0.35, 0)) @ _M.Diagonal((0.02, 0.6, 0.05, 1))
blade.parent, blade.parent_type, blade.parent_bone = att, "BONE", mR["hand_R"]
blade.matrix_world = Mh @ _M.Translation((0, 0.35, 0)) @ _M.Diagonal((0.02, 0.6, 0.05, 1))
bpy.context.view_layer.update()
w0, t0 = api._blade_segment(att, mR, "CL_blade_test", hb)
u = (t0 - w0).normalized()
bpy.ops.mesh.primitive_cylinder_add(radius=0.35, depth=0.03)
wall = bpy.context.active_object
wall.name = "CL_wall_test"
wall.matrix_world = _M.Translation(t0 - u * 0.15) @ u.to_track_quat("Z", "Y").to_matrix().to_4x4()
bpy.context.view_layer.update()
a0, b0 = max(sc.frame_start, fi - 12), fi + 12
before = {}
for f in range(a0, b0 + 1):
    sc.frame_set(f)
    before[f] = (att.matrix_world @ hb.head).copy()
bb = api.blade_block("Rig", "CL_blade_test", "CL_wall_test", frames=(a0, b0), release=4)
assert bb["contact_frames"] and fi in bb["contact_frames"], bb
assert bb["max_depth_cm"] > 10 and not bb["unsolved"] and bb["left_cm"] == 0.0, bb
fc = bb["first_contact"]
for f in range(a0, fc):
    sc.frame_set(f)
    assert ((att.matrix_world @ hb.head) - before[f]).length < 1e-3, ("moved before contact", f)
last = bb["contact_frames"][-1]
for f in range(last + 5, b0 + 1):
    sc.frame_set(f)
    assert ((att.matrix_world @ hb.head) - before[f]).length < 2e-3, ("not back after release", f)
for f in range(a0, b0 + 1):
    sc.frame_set(f)
    w_, t_ = api._blade_segment(att, mR, "CL_blade_test", hb)
    assert api._shield_hit(["CL_wall_test"], w_, t_) is None, ("blade through the shield", f)
results["blade_block"] = {k: bb[k] for k in ("contact_frames", "first_contact", "max_depth_cm", "left_cm")}
print("blade_block", results["blade_block"])

with open(os.path.join(OUT, "impact_report.json"), "w") as fh:
    json.dump(results, fh, indent=1)
print("PASS")
