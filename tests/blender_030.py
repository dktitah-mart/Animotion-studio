"""0.30: finisher pieces. Strike from the living stance (no pop at the join), kneel (feet
do not slide, the rear knee reaches the floor), hold_weapon (the hand stays in the
victim's bone, the attacker's feet stay planted). Run: blender -b -P tests/blender_030.py
(or bpy python). Needs the test models in test_assets/models (not in the repo)."""
import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import bpy
from mathutils import Matrix, Vector
import cascadeur_lite as cl
from cascadeur_lite import api

bpy.ops.wm.read_factory_settings(use_empty=True)
try:
    cl.register()
except ValueError:
    pass
sc = bpy.context.scene; sc.render.fps = 30
MD = os.path.join(HERE, "test_assets/models")
if not os.path.exists(os.path.join(MD, "mh_roman_3_body.glb")):
    print("SKIP: no test models"); sys.stdout.flush(); os._exit(0)


def load(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    return [o for o in bpy.data.objects if o not in before and o.type == "ARMATURE"][0]


rom = load(os.path.join(MD, "mh_roman_3_body.glb"))
gal = load(os.path.join(MD, "mh_gaul_body.glb"))
fails, res = [], {}

# 1) the cut from the stance: phases moved, no pop at the join
o = api.strike_from_stance("cut", preroll=30, armature=rom.name)
sh = o["info"]["shift"]
W = rom.matrix_world
prev = None; seam = 0.0
for f in range(20, sh + 7):
    sc.frame_set(f)
    h = {pb.name: (W @ pb.head).copy() for pb in rom.pose.bones}
    if prev:
        jn = max(h, key=lambda n: (h[n] - prev[n]).length)
        if (h[jn] - prev[jn]).length > seam:
            seam = (h[jn] - prev[jn]).length; res["seam_at"] = (f, jn)
    prev = h
res["stance_seam_m"] = round(seam, 4); res["shift"] = sh
if seam > 0.05: fails.append(("seam", seam))
if o["phases"]["contact"] < 40: fails.append(("phases", o["phases"]))

# 2) the Gaul in front of him: combat idle, then he kneels
gal.location = (0.25, -0.95, 0.0); gal.rotation_euler = (0, 0, 3.14159)
api.combat_idle(gal.name, frames=(1, 60), pose="guard_low")
bpy.context.view_layer.update()
kn = api.kneel(gal.name, start=40, frames=22, end_hold=4)
res["kneel"] = kn
if kn["foot_error_m"] > 0.01: fails.append(("kneel foot", kn["foot_error_m"]))
if kn["rear_knee_z"] > 0.16: fails.append(("knee off the floor", kn["rear_knee_z"]))
if kn["hips_drop_m"] < 0.18: fails.append(("hips drop", kn["hips_drop_m"]))

# 3) the Roman's hand rides the Gaul's left shoulder while he kneels
hw = api.hold_weapon(rom.name, victim=gal.name, start=39, frames=27, bone="upper_arm_L", pull=6)
res["hold"] = {k: v for k, v in hw.items() if k != "hand_path"}
if hw["hand_error_m"] > 0.01: fails.append(("hand", hw["hand_error_m"]))
if hw["foot_error_m"] > 0.01: fails.append(("hold foot", hw["foot_error_m"]))
for k, v in res.items():
    print("RES", k, v)
print("FAIL" if fails else "PASS", fails)
sys.stdout.flush(); os._exit(1 if fails else 0)
