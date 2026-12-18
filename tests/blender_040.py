"""0.40: a blade along its scabbard (api.slide_grip) and two hands on one weapon (api.two_hand_grip)
on the pack's body.
gladius_draw (the 0.39 clip from phases): the blade leaves the scabbard along its mouth's axis,
its tip and its handle move < 2 mm sideways off that axis until the tip is out; then it eases
into the clip's guard. A two-handed spear thrust: both fists stay on the shaft's axis on every
frame (< 1.5 mm); at full stretch the shaft slides through the front hand. A bow: the string hand pulls to the cheek and lets go on its frame.
Run: python tests/blender_040.py (bpy module) or blender -b -P tests/blender_040.py"""
import sys, os, math
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, ".."))
import bpy, bmesh, numpy as np
from mathutils import Vector, Matrix
import cascadeur_lite as cl
from cascadeur_lite import api, mapping, grip

bpy.ops.wm.read_factory_settings(use_empty=True)
try:
    cl.register()
except ValueError:
    pass
sc = bpy.context.scene
sc.render.fps = 30
BODY = os.path.join(here, "..", "hastatus_anim_pack", "clips_glb", "body_vat_safe.glb")
if len(sys.argv) > 1 and sys.argv[-1].endswith(".glb"):
    BODY = sys.argv[-1]
bpy.ops.import_scene.gltf(filepath=BODY)
arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
m = mapping.get_map(arm, bpy.data.texts)
FAIL = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        FAIL.append(msg)


def mesh(name, boxes):
    bm = bmesh.new()
    for c, s in boxes:
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation(c) @ Matrix.Diagonal((*s, 1)))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)
    return ob


def reset():
    if arm.animation_data:
        arm.animation_data.action = None
    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()


def line_dist(p, o, u):
    v = p - o
    return (v - u * v.dot(u)).length


# ---- props as in tests/blender_039.py: a scabbard on the right hip, the gladius in it
H = arm.pose.bones[m["hips"]].head
scab = mesh("Scabbard", [((0, 0, -0.31), (0.06, 0.025, 0.52))])
scab.parent = arm
scab.parent_type = "BONE"
scab.parent_bone = m["hips"]
Mseat = Matrix.LocRotScale(H + Vector((-0.215, -0.05, -0.05)), Matrix.Rotation(math.radians(25), 3, "X").to_quaternion(), None)
scab.matrix_world = Mseat
glad = mesh("Gladius", [((0, 0, -0.295), (0.05, 0.008, 0.50)), ((0, 0, -0.045), (0.10, 0.03, 0.02)),
                        ((0, 0, 0.0), (0.03, 0.03, 0.09)), ((0, 0, 0.055), (0.045, 0.04, 0.025))])
glad.parent = scab
glad.matrix_world = Mseat.copy()
shield = mesh("Scutum", [((0, 0.04, 0), (0.66, 0.012, 1.10)), ((0, 0, 0), (0.16, 0.016, 0.016))])
spear = mesh("Hasta", [((0, 0, 0.5), (0.03, 0.03, 2.2)), ((0, 0, 1.68), (0.02, 0.05, 0.18))])
bow = mesh("Bow", [((0, 0, 0), (0.03, 0.025, 1.5))])
bpy.context.view_layer.update()

# ---- 1) gladius_draw from phases, then the blade along the scabbard
reset()
r = api.compose_clip([
    {"frame": 1, "pose": "march_halt"},
    {"frame": 12, "pose": "march_halt", "hand_R": {"socket": "scabbard_grip"},
     "look": "scabbard_grip", "chest_turn_deg": -14},
    {"frame": 24, "hand_R": {"along": ("scabbard_axis", 0.52)}, "snap": 1.35,
     "orient": {"hand_R": {"ref": "blade", "dir": "scabbard_axis"}}},
    {"frame": 38, "pose": "guard", "step": {"foot": "L", "fwd": 0.24, "out": 0.05}},
], armature=arm.name, in_place=False, name="gladius_draw",
   anchors={"scabbard_grip": "Scabbard",
            "scabbard_axis": {"object": "Scabbard", "axis": "Z", "length": 0.55, "dir": "-Z"}},
   grips=[{"object": "Gladius", "hand": "R", "from": 12, "to": 38},
          {"object": "Scutum", "hand": "L", "from": 1, "to": 38}], overlap=0.7)
s = api.slide_grip("Gladius", "Scabbard", armature=arm.name, hand="R", clear_margin=0.02)
print("slide", s)
# the blade's own axis (local Z) and its tip against the scabbard's (which rides the hip), measured
# independently on every frame
tip_l = Vector((0, 0, -0.545))
grip_l = Vector((0, 0, 0.0))
lat, out_frame = 0.0, None
for f in range(12, 39):
    sc.frame_set(f)
    O, u, mouth = grip.rail(scab, "Z")
    Mw = glad.matrix_world
    tip, gp = Mw @ tip_l, Mw @ grip_l
    if (tip - mouth).dot(u) > 0.02 and out_frame is None:
        out_frame = f
    if out_frame is None:
        lat = max(lat, line_dist(tip, O, u), line_dist(gp, O, u))
print(f"  tip out of the mouth on frame {out_frame}, blade off the mouth's axis {lat * 1000:.2f} mm")
check(out_frame is not None and out_frame < 38, f"gladius_draw: the tip leaves the scabbard (frame {out_frame})")
check(lat < 0.002, f"gladius_draw: blade off the scabbard axis until the tip is out {lat * 1000:.2f} mm (< 2)")
check(s["fist_err_mm"] < 5.0, f"gladius_draw: the hand stays on the hilt ({s['fist_err_mm']} mm)")
# no jump where the rail hands over to the clip's guard
jump = 0.0
prev = None
for f in range(12, 39):
    sc.frame_set(f)
    t = glad.matrix_world.translation.copy()
    if prev is not None:
        jump = max(jump, (t - prev).length)
    prev = t
check(jump < 0.08, f"gladius_draw: the blade moves at most {jump * 1000:.1f} mm a frame (< 80)")
sc.frame_set(38)
hb = grip.hand_bone(arm, "R")
P, _ = grip.fist(arm, hb, "R")
check((glad.matrix_world.translation - P).length < 0.02,
      f"gladius_draw: in the fist at the guard ({(glad.matrix_world.translation - P).length * 1000:.1f} mm)")

# ---- 2) a two-handed spear thrust
for ob in (glad, shield):
    if ob.get("cl_grab"):
        api.release(ob.name, keep="original")
reset()
ph = [
    {"frame": 1, "pose": "guard", "hand_R": {"at": [-0.16, 0.12, 0.98]}, "hand_L": {"at": [0.02, -0.28, 1.08]},
     "orient": {"hand_R": {"ref": "blade", "dir": [0.12, -1.0, 0.18]}}},
    {"frame": 12, "hand_R": {"at": [-0.12, 0.26, 1.02]}, "hand_L": {"at": [0.04, -0.14, 1.10]},
     "chest_turn_deg": -12, "orient": {"hand_R": {"ref": "blade", "dir": [0.1, -1.0, 0.16]}}},
    {"frame": 20, "hand_R": {"at": [-0.04, -0.30, 1.12]}, "hand_L": {"at": [0.08, -0.70, 1.18]},
     "snap": 1.6, "chest_turn_deg": 10, "step": {"foot": "L", "fwd": 0.18},
     "orient": {"hand_R": {"ref": "blade", "dir": [0.08, -1.0, 0.1]}}},
    {"frame": 34, "pose": "guard", "hand_R": {"at": [-0.16, 0.12, 0.98]}, "hand_L": {"at": [0.02, -0.28, 1.08]},
     "orient": {"hand_R": {"ref": "blade", "dir": [0.12, -1.0, 0.18]}}},
]
api.compose_clip(ph, armature=arm.name, in_place=False, name="spear_thrust")
sc.frame_set(1)
hr = grip.hand_bone(arm, "R")
P, R = grip.fist(arm, hr, "R")
ax = R.col[0].copy()
if ax.y > 0:
    ax = -ax
spear.matrix_world = Matrix.LocRotScale(P, Vector((0, 0, 1)).rotation_difference(ax), None)
bpy.context.view_layer.update()
t = api.two_hand_grip("Hasta", armature=arm.name, primary="R", secondary="L", offset_m=0.40, frames=(1, 34))
print("two hands", t)
hl = grip.hand_bone(arm, "L")
emax = {"R": 0.0, "L": 0.0}
for f in range(1, 35):
    sc.frame_set(f)
    Mw = spear.matrix_world
    o = Mw.translation
    a_ = (Mw.to_3x3() @ Vector((0, 0, 1))).normalized()
    for s_, hb_ in (("R", hr), ("L", hl)):
        Pf, _ = grip.fist(arm, hb_, s_)
        emax[s_] = max(emax[s_], line_dist(Pf, o, a_))
print(f"  fists off the shaft axis: R {emax['R'] * 1000:.3f} mm, L {emax['L'] * 1000:.3f} mm")
check(emax["R"] < 0.0015 and emax["L"] < 0.0015,
      f"spear thrust: both fists on the shaft every frame (R {emax['R'] * 1000:.3f}, L {emax['L'] * 1000:.3f} mm < 1.5)")
sc.frame_set(1)
d0 = (grip.fist(arm, hl, "L")[0] - grip.fist(arm, hr, "R")[0]).length
sc.frame_set(20)
d1 = (grip.fist(arm, hl, "L")[0] - grip.fist(arm, hr, "R")[0]).length
check(abs(d0 - 0.40) < 0.003, f"spear thrust: hands {d0:.3f} m apart on the shaft at the start (0.40)")
# at full stretch the shaft slides through the front hand (it stays on the axis, the gap shrinks)
print(f"  at the thrust (frame 20) the hands are {d1:.3f} m apart, the shaft slid on {t['slid_frames']} frames")
check(0.15 < d1 <= 0.403, f"spear thrust: the front hand slides back along the shaft at full stretch ({d1:.3f} m)")

# ---- 3) a bow: the left hand holds it, the right pulls the string to the cheek and lets go
api.release("Hasta", keep="frame")
reset()
api.compose_clip([
    {"frame": 1, "pose": "march_halt", "hand_L": {"at": [0.10, -0.45, 1.40]}, "hand_R": {"at": [0.02, -0.40, 1.38]}},
    {"frame": 30, "pose": "march_halt", "hand_L": {"at": [0.10, -0.50, 1.42]}, "hand_R": {"at": [0.02, -0.40, 1.38]}},
], armature=arm.name, in_place=False, name="bow_draw")
sc.frame_set(1)
hl = grip.hand_bone(arm, "L")
P, R = grip.fist(arm, hl, "L")
bow.matrix_world = Matrix.LocRotScale(P, Vector((0, 0, 1)).rotation_difference(R.col[0]), None)
bpy.context.view_layer.update()
cheek = arm.matrix_world @ arm.pose.bones[m["head"]].head + Vector((-0.06, -0.08, -0.04))
b = api.two_hand_grip("Bow", armature=arm.name, primary="L", secondary="R", offset_m=0.0, frames=(1, 30),
                      mode="bow_draw", draw_to=list(cheek), release_frame=24)
print("bow", b)
sc.frame_set(24)
hr = grip.hand_bone(arm, "R")
dc = (arm.matrix_world @ arm.pose.bones[hr].head - cheek).length
check(dc < 0.01, f"bow: the string hand at the cheek on the release frame ({dc * 1000:.1f} mm)")

print("RESULT", "FAIL" if FAIL else "PASS", FAIL)
