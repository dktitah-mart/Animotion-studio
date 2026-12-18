import os
import sys
import math
from collections import defaultdict, deque
import bpy
import numpy as np
from mathutils import Vector, Euler

# 0.36: the add-on from this repository (cascader-lite), which has api.grab ("Take in hand")
REPO = os.environ.get("CASCADEUR_LITE_REPO") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO)
from cascadeur_lite import api

GAME = r"C:\Users\Admin\Documents\RomeVSKarfagen"
BODY_GLB = os.path.join(GAME, "models", "studio_src", "mh_roman_1", "body.glb")
SCUTUM_GLB = os.path.join(GAME, "models", "equipments", "prop_02_LOD0.glb")
# 0.36: no game folder on this machine -> the copies in hastatus_anim_pack/props
_PROPS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "props")
BODY_GLB = BODY_GLB if os.path.exists(BODY_GLB) else os.path.join(_PROPS, "body.glb")
SCUTUM_GLB = SCUTUM_GLB if os.path.exists(SCUTUM_GLB) else os.path.join(_PROPS, "prop_02_LOD0.glb")
OUT_V4 = r"C:\Users\Admin\.gemini\antigravity\brain\05621b90-1b0b-4ba5-b7b5-e33ac9a919ed\scratch\hastatus_march_v4"
os.makedirs(OUT_V4, exist_ok=True)

TEST_ONLY = "--test" in sys.argv

MARCH_KIT = [
    {"kg": 6.5, "where": "torso"},
    {"kg": 2.0, "where": "head"},
    {"kg": 6.5, "where": "hand_L"},
    {"kg": 1.8, "where": "belt"},
    {"kg": 1.5, "where": "feet"},
]

def find_bone(arm_obj, candidates):
    for c in candidates:
        for b in arm_obj.data.bones:
            if b.name.lower() == c.lower() or b.name.lower().endswith(c.lower()):
                return b.name
    return None

def fix_thigh_under_tunic(body_ob):
    """Identify welded geometric pieces:
    - Leg pieces (z_min < 0.05, z_max ~ 0.756): tuck hidden upper-thigh vertices (z > 0.49)
      smoothly inward toward the leg axis so bare thigh skin never pokes through the tunic skirt!
      (Preserves exact vertex count/order for VAT compatibility, while eliminating poke-through;
      can also delete faces z > 0.55 if rebuilding mesh.bin).
    - Tunic skirt piece (z ~ 0.52..1.08, n ~ 2097): flare lower front/back hem slightly (+12mm)
      so it drapes cleanly over the knee & greave top during wide strides."""
    me = body_ob.data
    pos_map = defaultdict(list)
    for v in me.vertices:
        pos_map[(round(v.co.x, 4), round(v.co.y, 4), round(v.co.z, 4))].append(v.index)
    adj = [[] for _ in range(len(me.vertices))]
    for idxs in pos_map.values():
        for a in idxs[1:]:
            adj[idxs[0]].append(a)
            adj[a].append(idxs[0])
    for p in me.polygons:
        vs = list(p.vertices)
        for i in range(len(vs)):
            a, b = vs[i], vs[(i + 1) % len(vs)]
            adj[a].append(b)
            adj[b].append(a)
    seen = [False] * len(me.vertices)
    tucked = 0
    flared = 0
    for i in range(len(me.vertices)):
        if seen[i]:
            continue
        q = deque([i])
        seen[i] = True
        comp = []
        while q:
            u = q.popleft()
            comp.append(u)
            for w in adj[u]:
                if not seen[w]:
                    seen[w] = True
                    q.append(w)
        zs = [me.vertices[v].co.z for v in comp]
        zmin, zmax = min(zs), max(zs)
        # Bare leg meshes (sandal/foot bottom up to 0.756m under tunic)
        if len(comp) > 700 and zmin < 0.05 and 0.70 < zmax < 0.82:
            # Compute horizontal center of upper thigh at each height slice
            upper = [me.vertices[v].co for v in comp if me.vertices[v].co.z > 0.48]
            cx = sum(c.x for c in upper) / max(len(upper), 1)
            cy = sum(c.y for c in upper) / max(len(upper), 1)
            for vi in comp:
                co = me.vertices[vi].co
                if co.z > 0.47:
                    # Smoothly shrink thigh cross-section under tunic (0% at knee z=0.47 -> 55% at z>=0.57)
                    t = min(1.0, (co.z - 0.47) / 0.095)
                    shrink = 0.58 * (t * t * (3.0 - 2.0 * t))
                    me.vertices[vi].co = Vector((
                        co.x + (cx - co.x) * shrink,
                        co.y + (cy - co.y) * shrink,
                        co.z,
                    ))
                    tucked += 1
        # Tunic skirt mesh (z ~ 0.529..1.078)
        elif len(comp) > 1500 and 0.50 < zmin < 0.58 and 1.00 < zmax < 1.15:
            for vi in comp:
                co = me.vertices[vi].co
                if co.z < 0.80:
                    w = min(1.0, (0.80 - co.z) / 0.25)
                    r = math.hypot(co.x, co.y)
                    if r > 1e-4:
                        # Gentle 14mm outward drape clearance at hem
                        me.vertices[vi].co = Vector((
                            co.x + (co.x / r) * 0.014 * w,
                            co.y + (co.y / r) * 0.016 * w,
                            co.z,
                        ))
                        flared += 1
    me.update()
    print(f"TUNIC_FIX: tucked_thigh_verts={tucked} flared_skirt_verts={flared}")

def add_skirt_secondary(body_ob, f_start, f_end, fpc):
    if body_ob.data.shape_keys is None:
        body_ob.shape_key_add(name="Basis", from_mix=False)
    sk_sway = body_ob.shape_key_add(name="SkirtSway", from_mix=False)
    sk_bounce = body_ob.shape_key_add(name="SkirtBounce", from_mix=False)
    for v in body_ob.data.vertices:
        z = v.co.z
        r = math.hypot(v.co.x, v.co.y)
        if 0.50 <= z <= 0.82 and r > 0.155:
            w = max(0.0, min(1.0, (0.82 - z) / 0.27)) ** 1.3
            nx, ny = v.co.x / max(r, 1e-4), v.co.y / max(r, 1e-4)
            sk_sway.data[v.index].co = v.co + Vector((0.010 * w, 0.007 * w * (1.0 if v.co.x > 0 else -1.0), 0.0))
            sk_bounce.data[v.index].co = v.co + Vector((nx * 0.010 * w, ny * 0.010 * w + 0.008 * w, -0.006 * w))
    for f in range(f_start, f_end + 1):
        u = ((f - f_start - 2.2) / float(fpc)) % 1.0
        sk_sway.value = math.sin(2.0 * math.pi * u)
        sk_sway.keyframe_insert("value", frame=f)
        sk_bounce.value = 0.5 * (1.0 - math.cos(4.0 * math.pi * u))
        sk_bounce.keyframe_insert("value", frame=f)

def import_scutum_centered_on_handle(glb_path, target_len=1.10):
    b0 = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=glb_path)
    objs = [o for o in bpy.data.objects if o not in b0]
    meshes = [o for o in objs if o.type == "MESH"]
    if len(meshes) > 1:
        bpy.ops.object.select_all(action="DESELECT")
        for m in meshes:
            m.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        bpy.ops.object.join()
    ob = meshes[0]
    if ob.parent:
        mw = ob.matrix_world.copy()
        ob.parent = None
        ob.matrix_world = mw
    for o in objs:
        if o != ob and o.name in bpy.data.objects:
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    zs = [v.co.z for v in ob.data.vertices]
    xs = [v.co.x for v in ob.data.vertices]
    h = max(zs) - min(zs)
    cx = 0.5 * (min(xs) + max(xs))
    gz = min(zs) + 0.50 * h
    scale = target_len / max(h, 1e-4)
    # Find center Y of the horizontal handle bar near center (|x| < 0.06, |z - gz| < 0.03)
    center_ys = [v.co.y for v in ob.data.vertices if abs(v.co.x - cx) < 0.05 and abs(v.co.z - gz) < 0.025]
    # Backmost vertices at center are the handle bar; frontmost is the umbo tip!
    y_back = max(center_ys) if center_ys else 0.0
    y_front = min(center_ys) if center_ys else 0.0
    print(f"SCUTUM CENTER Y: front_umbo={y_front:.4f} back_handle={y_back:.4f}")
    # Put origin right on the back handle bar (y_back - 0.008) so palm sits behind the plank, never poking through front!
    gy = y_back - 0.008
    for v in ob.data.vertices:
        v.co = (v.co - Vector((cx, gy, gz))) * scale
    ob.data.update()
    return ob

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.fps = 30
sc.render.fps_base = 1.0

bpy.ops.mesh.primitive_plane_add(size=28.0, location=(0.0, -4.5, -0.0085))
ground = bpy.context.active_object
gmat = bpy.data.materials.new("GroundGrid")
gmat.use_nodes = True
nt = gmat.node_tree
bsdf = nt.nodes["Principled BSDF"]
chk = nt.nodes.new("ShaderNodeTexChecker")
chk.inputs["Scale"].default_value = 56.0
chk.inputs["Color1"].default_value = (0.32, 0.34, 0.28, 1.0)
chk.inputs["Color2"].default_value = (0.24, 0.26, 0.21, 1.0)
nt.links.new(chk.outputs["Color"], bsdf.inputs["Base Color"])
bsdf.inputs["Roughness"].default_value = 0.9
ground.data.materials.append(gmat)

world = bpy.data.worlds.new("World")
sc.world = world
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs["Color"].default_value = (0.55, 0.65, 0.78, 1.0)
bg.inputs["Strength"].default_value = 0.8

bpy.ops.object.light_add(type="SUN", location=(5.0, -5.0, 8.0))
sun = bpy.context.active_object
sun.data.energy = 3.5
sun.rotation_euler = Euler((math.radians(48.0), math.radians(12.0), math.radians(-38.0)), "XYZ")

before = set(bpy.data.objects)
bpy.ops.import_scene.gltf(filepath=BODY_GLB, bone_heuristic="FORTUNE")
new_objs = [o for o in bpy.data.objects if o not in before]
arm = [o for o in new_objs if o.type == "ARMATURE"][0]
body_ob = max([o for o in new_objs if o.type == "MESH"], key=lambda o: len(o.data.vertices))
bpy.context.view_layer.objects.active = arm

fix_thigh_under_tunic(body_ob)

res = api.walk(
    arm.name,
    in_place=False,
    cycles=3,
    cycle_s=0.98,
    step_m=0.66,
    load=MARCH_KIT,
    overlap=0.45,
    variation=0.0,
    props=True,
    fist=0.0,
    live={"pelvis": 1.15, "trunk": 1.35, "arms": 1.15, "head": 1.0},
    shield_carry="side",
)
f_start, f_end = res["doc"]["frame_range"]
sc.frame_start, sc.frame_end = f_start, f_end
api.hand_curl(arm.name, 0.92, frames=(f_start, f_end), sides="L")
api.hand_curl(arm.name, 0.60, frames=(f_start, f_end), sides="R")
add_skirt_secondary(body_ob, f_start, f_end, res["doc"]["walk"]["frames_per_cycle"])

scutum = import_scutum_centered_on_handle(SCUTUM_GLB, 1.10)
cl_shield = bpy.data.objects[res["props"]["shield"]]
scutum.parent = cl_shield
# Handle bar is now at local (0,0,0); palm center is ~4.5cm below wrist bone head and 1.5cm outward from wrist head
scutum.location = Vector((0.0, -0.018, -0.045))
scutum.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
# 0.36: CL_shield only gives the lagging turn; the bar goes into the left fist and stays there.
# follow="object": the wrist turns with the shield's lag, then the shield rides the hand
# (parented to CL_grip_scutum on the hand bone). curl=None keeps the 0.92 fist above.
sc.frame_set(f_start)
held = api.grab(scutum.name, armature=arm.name, side="L", follow="object", curl=None)
print("SCUTUM_GRAB:", held)

cam_data = bpy.data.cameras.new("Cam")
cam_data.lens = 39.0
cam = bpy.data.objects.new("Cam", cam_data)
sc.collection.objects.link(cam)
sc.camera = cam

target = bpy.data.objects.new("CamTarget", None)
sc.collection.objects.link(target)
hips_bone = find_bone(arm, ["mixamorig:Hips", "Hips", "pelvis"])
speed = float(res["speed_mps"])
sc.frame_set(f_start)
y0 = (arm.matrix_world @ arm.pose.bones[hips_bone].head).y

for f in range(f_start, f_end + 1):
    t = (f - f_start) / float(sc.render.fps)
    cy = y0 - speed * t
    target.location = Vector((0.0, cy, 0.90))
    target.keyframe_insert("location", frame=f)
    cam.location = Vector((-3.2, cy - 3.0, 1.50))
    cam.keyframe_insert("location", frame=f)

tc = cam.constraints.new("TRACK_TO")
tc.target = target
tc.track_axis = "TRACK_NEGATIVE_Z"
tc.up_axis = "UP_Y"

sc.render.engine = "BLENDER_EEVEE_NEXT"
sc.render.resolution_x = 1280
sc.render.resolution_y = 720
sc.render.resolution_percentage = 100
sc.eevee.taa_render_samples = 16
sc.view_settings.view_transform = "AgX"

if TEST_ONLY:
    # Check extreme right-leg forward (frame 16), extreme left-leg forward (frame 2), both sides!
    for tag, fr, side_x in [
        ("right_lleg_fwd", f_start + 1, -3.2),
        ("right_rleg_fwd", f_start + 16, -3.2),
        ("left_lleg_fwd", f_start + 1, 3.2),
        ("left_mid", f_start + 9, 3.2),
    ]:
        cam.animation_data_clear()
        cy = y0 - speed * ((fr - f_start) / float(sc.render.fps))
        target.location = Vector((0.0, cy, 0.90))
        cam.location = Vector((side_x, cy - 3.0, 1.50))
        sc.frame_set(fr)
        sc.render.filepath = os.path.join(OUT_V4, f"test_{tag}.png")
        bpy.ops.render.render(write_still=True)
    print("TEST_V4_DONE")
else:
    idx = 1
    for f in range(f_start, f_end):
        sc.frame_set(f)
        sc.render.filepath = os.path.join(OUT_V4, f"frame_{idx:04d}.png")
        bpy.ops.render.render(write_still=True)
        idx += 1
    cam.animation_data_clear()
    for f in range(f_start, f_end + 1):
        t = (f - f_start) / float(sc.render.fps)
        cy = y0 - speed * t
        cam.location = Vector((3.2, cy - 3.0, 1.50))
        cam.keyframe_insert("location", frame=f)
    for f in range(f_start, f_end):
        sc.frame_set(f)
        sc.render.filepath = os.path.join(OUT_V4, f"frame_{idx:04d}.png")
        bpy.ops.render.render(write_still=True)
        idx += 1
    print("RENDER_V4_DONE total_frames=", idx - 1)
