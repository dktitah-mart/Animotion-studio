"""0.39: clips from phases (api.compose_clip, core/compose.py) on the pack's body.
Three clips, each described in at most 25 lines of phases + grips: gladius_draw (march halt ->
hand on the hilt -> blade out along the scabbard -> guard with a step), pilum_throw (guard ->
wind-up with a stride -> release with snap -> follow-through -> guard, the pilum flies) and
centurion_point_order (halt -> arm up -> point at the target -> halt).
Checks: the skin of a planted foot slips < 2 mm, no knee or elbow locks straight or bends the
wrong way, and the clip ends exactly in its last pose: gladius_draw and pilum_throw on the bones of
combat_idle's frame 1 (guard), all three on the key of the pose itself.
Run: python tests/blender_039.py (bpy module) or blender -b -P tests/blender_039.py"""
import sys, os, math
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, ".."))
import bpy, bmesh, numpy as np
from mathutils import Vector, Matrix
import cascadeur_lite as cl
from cascadeur_lite import api, mapping
from cascadeur_lite.core import compose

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
body = max([o for o in bpy.data.objects if o.type == "MESH" and o.find_armature() == arm],
           key=lambda o: len(o.data.vertices))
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


# ---- props: a scabbard on the right hip (origin = the seated grip, +Z out of the mouth, its top
# tilted forward), a gladius in it (origin on its grip), a shield bar, a pilum
hips_b = m["hips"]
H = arm.pose.bones[hips_b].head
scab = mesh("Scabbard", [((0, 0, -0.31), (0.06, 0.025, 0.52))])
scab.parent = arm
scab.parent_type = "BONE"
scab.parent_bone = hips_b
Mseat = Matrix.LocRotScale(H + Vector((-0.215, -0.05, -0.05)), Matrix.Rotation(math.radians(25), 3, "X").to_quaternion(), None)
scab.matrix_world = Mseat
glad = mesh("Gladius", [((0, 0, -0.295), (0.05, 0.008, 0.50)), ((0, 0, -0.045), (0.10, 0.03, 0.02)),
                        ((0, 0, 0.0), (0.03, 0.03, 0.09)), ((0, 0, 0.055), (0.045, 0.04, 0.025))])
glad.parent = scab
glad.matrix_world = Mseat.copy()
shield = mesh("Scutum", [((0, 0.04, 0), (0.66, 0.012, 1.10)), ((0, 0, 0), (0.16, 0.016, 0.016))])
pil = mesh("Pilum", [((0, 0, 0.35), (0.024, 0.024, 1.40)), ((0, 0, 1.30), (0.012, 0.012, 0.60))])
bpy.context.view_layer.update()

# foot skin
gi = {g.index: g.name for g in body.vertex_groups}
fb = {s: {m["foot_" + s]} | {c.name for c in arm.pose.bones[m["foot_" + s]].children_recursive} for s in "LR"}
fv = {s: [] for s in "LR"}
for v in body.data.vertices:
    w = {gi[g.group]: g.weight for g in v.groups}
    for s in "LR":
        if sum(x for n, x in w.items() if n in fb[s]) > 0.5:
            fv[s].append(v.index)
fv = {s: np.array(x) for s, x in fv.items()}


def verts():
    dg = bpy.context.evaluated_depsgraph_get()
    ob = body.evaluated_get(dg)
    me = ob.to_mesh()
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    ob.to_mesh_clear()
    co = co.reshape(-1, 3)
    M = np.array(body.matrix_world)
    return co @ M[:3, :3].T + M[:3, 3]


def W(n):
    return arm.matrix_world @ arm.pose.bones[m[n]].head


def bend(a, b, c):
    """Angle (deg) the limb bends at b: 0 = locked straight."""
    u, v = (b - a), (c - b)
    return math.degrees(u.angle(v, 0.0))


def measure(doc):
    """(slip_mm, knee_min_deg, knee_back, elbow_min_deg) over the clip (in_place=False doc)."""
    f0, f1 = doc["frame_range"]
    V = {}
    for f in range(f0, f1 + 1):
        sc.frame_set(f)
        V[f] = verts()
    slip = 0.0
    for s in "LR":
        for a, b in doc["contacts"]["foot_" + s]:
            if b - a < 2:
                continue
            Z = V[a][fv[s], 2]
            sel = fv[s][Z < Z.min() + 0.002]
            pts = np.array([V[f][sel, :2] for f in range(a, b + 1)])
            slip = max(slip, float(np.max(np.linalg.norm(pts - pts[0], axis=2))) * 1000.0)
    kmin, kback, emin = 180.0, 0, 180.0
    for f in range(f0, f1 + 1):
        sc.frame_set(f)
        hq = (arm.matrix_world @ arm.pose.bones[m["hips"]].matrix).to_quaternion()
        hr = (arm.matrix_world @ arm.data.bones[m["hips"]].matrix_local).to_quaternion()
        fwd = (hq @ hr.inverted()) @ Vector((0, -1, 0))
        fwd.z = 0.0
        fwd.normalize()
        for s in "LR":
            hip, kn, an = W("thigh_" + s), W("shin_" + s), W("foot_" + s)
            bk = bend(hip, kn, an)
            kmin = min(kmin, bk)
            mid = (hip + an) * 0.5
            if bk > 4.0 and (kn - mid).dot(fwd) < 0:
                kback += 1
            emin = min(emin, bend(W("upper_arm_" + s), W("forearm_" + s), W("hand_" + s)))
    return slip, kmin, kback, emin


def heads(frame):
    sc.frame_set(frame)
    return {pb.name: arm.matrix_world @ pb.head for pb in arm.pose.bones}


# ---- the three clips: each description is the text below (<= 25 lines)
CLIPS = {}
CLIPS["gladius_draw"] = '''dict(phases=[
    {"frame": 1, "pose": "march_halt"},
    {"frame": 12, "pose": "march_halt", "hand_R": {"socket": "scabbard_grip"},
     "look": "scabbard_grip", "chest_turn_deg": -14},
    {"frame": 24, "hand_R": {"along": ("scabbard_axis", 0.52)}, "snap": 1.35,
     "orient": {"hand_R": {"ref": "blade", "dir": "scabbard_axis"}}},
    {"frame": 38, "pose": "guard", "step": {"foot": "L", "fwd": 0.24, "out": 0.05}},
], anchors={"scabbard_grip": "Scabbard",
            "scabbard_axis": {"object": "Scabbard", "axis": "Z", "length": 0.55, "dir": "-Z"}},
   grips=[{"object": "Gladius", "hand": "R", "from": 12, "to": 38},
          {"object": "Scutum", "hand": "L", "from": 1, "to": 38}],
   overlap=0.7)'''
CLIPS["pilum_throw"] = '''dict(phases=[
    {"frame": 1, "pose": "guard"},
    {"frame": 14, "hand_R": {"at": [-0.30, 0.22, 1.50]}, "chest_turn_deg": -30,
     "look": "target", "step": {"foot": "L", "fwd": 0.22}, "label": "wind_up"},
    {"frame": 22, "hand_R": {"at": [-0.14, -0.50, 1.62]}, "chest_turn_deg": 20, "snap": 1.8,
     "look": "target", "event": "release", "label": "release"},
    {"frame": 30, "hand_R": {"at": [0.02, -0.42, 1.02]}, "chest_turn_deg": 25,
     "hips": {"offset": [0.0, -0.05, -0.02]}, "label": "follow_through"},
    {"frame": 52, "pose": "guard", "step": {"foot": "R", "fwd": 0.22}},
], anchors={"target": [0.0, -12.0, 1.4]},
   grips=[{"object": "Pilum", "hand": "R", "from": 1, "to": 22, "after": "throw"}],
   overlap=0.5)'''
CLIPS["centurion_point_order"] = '''dict(phases=[
    {"frame": 1, "pose": "march_halt"},
    {"frame": 10, "hand_R": {"at": [-0.24, -0.10, 1.80]}, "chest_turn_deg": -10,
     "look": "order_target", "label": "arm_up"},
    {"frame": 20, "hand_R": {"at": [-0.16, -0.60, 1.55]}, "snap": 1.5, "look": "order_target",
     "orient": {"hand_R": {"ref": "fist", "dir": [0.1, -1.0, 0.15]}}, "label": "point"},
    {"frame": 34, "hand_R": {"at": [-0.16, -0.60, 1.55]}, "look": "order_target",
     "orient": {"hand_R": {"ref": "fist", "dir": [0.1, -1.0, 0.15]}}, "label": "hold"},
    {"frame": 50, "pose": "march_halt", "label": "halt"},
], anchors={"order_target": [-2.0, -10.0, 1.6]}, overlap=0.6)'''

lib = compose.aj.load(api.BUNDLED_POSES)
k0 = api._arm_fit(arm, m)[0]
for nm, txt in CLIPS.items():
    n_lines = len(txt.splitlines())
    spec = eval(txt)
    reset()
    for ob in (glad, shield, pil):
        if ob.get("cl_grab"):
            api.release(ob.name, keep="frame")
        if ob.animation_data:
            ob.animation_data_clear()
    glad.parent = scab
    glad.matrix_world = Mseat.copy()
    bpy.context.view_layer.update()
    # the pilum starts in the right fist of the first pose, nose forward and a little up
    if nm == "pilum_throw":
        api.compose_clip(spec["phases"][:1], armature=arm.name, import_anim=True, name="p0")
        sc.frame_set(1)
        Ph = arm.matrix_world @ arm.pose.bones[m["hand_R"]].tail
        pil.matrix_world = Matrix.LocRotScale(Ph, Vector((0, 0, 1)).rotation_difference(Vector((0, -0.94, 0.34))), None)
        reset()
    kw = {k: v for k, v in spec.items() if k != "grips"}
    # 1) in the world (feet, joints, grips)
    r = api.compose_clip(armature=arm.name, in_place=False, grips=spec.get("grips"), name=nm, **kw)
    doc = r["doc"]
    sl, kmin, kback, emin = measure(doc)
    print(f"{nm}: {n_lines} lines, frames {doc['frame_range']}, {doc['note']}")
    print(f"  compose {doc['compose']}")
    check(n_lines <= 25, f"{nm}: described in {n_lines} lines (<= 25)")
    check(sl < 2.0, f"{nm}: planted foot skin slip {sl:.2f} mm (< 2)")
    check(kmin > 2.0 and kback == 0, f"{nm}: knees bend >= {kmin:.1f} deg, {kback} frames bent backwards")
    check(emin > 4.0, f"{nm}: elbows bend >= {emin:.1f} deg")
    for g in r.get("grips") or []:
        print(f"  grip {g['object']}: fist_err {g['fist_err_mm']} mm, wrist {g['wrist_deg_max']} deg"
              + (f", throw {g['throw']}" if g.get("throw") else ""))
        check(g["fist_err_mm"] < 5.0, f"{nm}: {g['object']} handle in the fist (err {g['fist_err_mm']} mm)")
        if g.get("throw"):
            check(g["throw"]["speed_mps"] > 6.0, f"{nm}: pilum leaves the hand at {g['throw']['speed_mps']} m/s")
    if nm == "gladius_draw":
        # the hand is on the hilt at frame 12 and the blade comes out along the scabbard
        sc.frame_set(12)
        from cascadeur_lite import grip as gp
        P, _ = gp.fist(arm, gp.hand_bone(arm, "R"), "R")
        d12 = (P - scab.matrix_world.translation).length * 1000
        print(f"  frame 12: fist to the seated grip {d12:.1f} mm")
        check(d12 < 25.0, f"{nm}: fist reaches the hilt at frame 12 ({d12:.1f} mm)")
    # 2) in place: the last frame is the pose itself
    reset()
    r2 = api.compose_clip(armature=arm.name, in_place=True, name=nm, **kw)
    d2 = r2["doc"]
    last_ph = spec["phases"][-1]["pose"]
    p, pole = compose.resolve_pose(last_ph, lib, 30)
    kl = d2["keys"][-1]
    err = max(float(np.max(np.abs(np.asarray(kl["p"][n]) - p[n] * k0))) for n in p)
    errp = max(float(np.max(np.abs(np.asarray(kl["pole"][n]) - pole[n] * k0))) for n in pole)
    check(err < 1e-4 and errp < 1e-4 and not kl.get("orient"),
          f"{nm}: last key = pose {last_ph!r} (points {err*1000:.3f} mm, poles {errp*1000:.3f} mm), root_end {d2.get('root_end')}")
    if last_ph == "guard":
        hc = heads(d2["frame_range"][1])
        reset()
        api.combat_idle(arm.name, frames=(1, 2))
        hi = heads(1)
        e = max((hc[n] - hi[n]).length for n in hc) * 1000
        check(e < 1.0, f"{nm}: last frame bones = combat_idle frame 1 (max {e:.3f} mm)")

print("RESULT", "FAIL" if FAIL else "PASS", FAIL)
