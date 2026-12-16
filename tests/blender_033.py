"""0.33: the easy run on the test rig. The knee lands soft (not a crouch), the elbows stay
bent near 90 deg, the hands close into a loose fist, and a walk keeps its open hands."""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import bpy, numpy as np
import cascadeur_lite as cl
from cascadeur_lite import api, mapping
bpy.ops.wm.read_factory_settings(use_empty=True)
try:
    cl.register()
except ValueError:
    pass
sc = bpy.context.scene
sc.render.fps = 30
here = os.path.dirname(os.path.abspath(__file__))
bpy.ops.import_scene.gltf(filepath=os.path.join(here, "..", "test_assets", "models", "mh_roman_3_body.glb"))
a = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
if a.animation_data:
    a.animation_data.action = None
m = mapping.get_map(a, bpy.data.texts)
W = lambda b: np.array(a.matrix_world @ a.pose.bones[b].head)
u = lambda v: v / np.linalg.norm(v)
ang = lambda p, q, r: math.degrees(math.acos(np.clip(u(q - p) @ u(r - q), -1, 1)))
o = api.walk(a.name, in_place=True, gait="jog")
d = o["doc"]
assert d["walk"]["running"] and o.get("fingers", 0) >= 20, o.get("fingers")
f0, f1 = d["frame_range"]
st = d["contacts"]["foot_L"][0]
kL, elb, hz = [], [], []
for f in range(f0, f1):
    sc.frame_set(f)
    kL.append(ang(W(m["thigh_L"]), W(m["shin_L"]), W(m["foot_L"])))
    elb += [ang(W(m["upper_arm_" + s]), W(m["forearm_" + s]), W(m["hand_" + s])) for s in "LR"]
strike, peak = kL[0], max(kL[st[0] - 1:st[1]])
assert 20 < strike < 38, strike           # 0.32: 44 deg, a crouched run
assert 35 < peak < 52, peak               # 0.32: 62 deg
assert 65 < min(elb) and max(elb) < 110, (min(elb), max(elb))
pb = a.pose.bones["mixamorig:LeftHandIndex2"]
assert pb.rotation_quaternion.angle > math.radians(25), pb.rotation_quaternion
# a walk keeps the rest hand
for pbn in a.pose.bones:
    pbn.rotation_quaternion = (1, 0, 0, 0)
w = api.walk(a.name, in_place=True)
assert "fingers" not in w
print("PASS blender_033", {"strike": round(strike, 1), "stance_peak": round(peak, 1),
                           "elbow": (round(min(elb), 1), round(max(elb), 1)), "fingers": o["fingers"]})
os._exit(0)
