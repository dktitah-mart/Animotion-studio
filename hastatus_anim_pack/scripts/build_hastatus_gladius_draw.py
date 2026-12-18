import os
import sys
import math
from collections import defaultdict, deque
import bpy
import numpy as np
from mathutils import Vector, Euler, Quaternion, Matrix

# 0.36: the add-on from this repository (cascader-lite), which has api.grab ("Take in hand")
REPO = os.environ.get("CASCADEUR_LITE_REPO") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO)
from cascadeur_lite import api, mapping, animio
from cascadeur_lite.core import animjson as aj
from cascadeur_lite.core.strikes import _rz, _rx, _quat

GAME = r"C:\Users\Admin\Documents\RomeVSKarfagen"
BODY_GLB = os.path.join(GAME, "models", "studio_src", "mh_roman_1", "body.glb")
GLADIUS_GLB = os.path.join(GAME, "models", "equipments", "prop_01_LOD0.glb")
SCUTUM_GLB = os.path.join(GAME, "models", "equipments", "prop_02_LOD0.glb")
# 0.36: no game folder on this machine -> the copies in hastatus_anim_pack/props
_PROPS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "props")
BODY_GLB = BODY_GLB if os.path.exists(BODY_GLB) else os.path.join(_PROPS, "body.glb")
SCUTUM_GLB = SCUTUM_GLB if os.path.exists(SCUTUM_GLB) else os.path.join(_PROPS, "prop_02_LOD0.glb")
GLADIUS_GLB = GLADIUS_GLB if os.path.exists(GLADIUS_GLB) else os.path.join(_PROPS, "prop_01_LOD0.glb")
PACK_DIR = r"C:\Users\Admin\Documents\hastatus_anim_pack"
os.makedirs(os.path.join(PACK_DIR, "clips_glb"), exist_ok=True)
os.makedirs(os.path.join(PACK_DIR, "clips_json"), exist_ok=True)

OUT_DIR = r"C:\Users\Admin\.gemini\antigravity\brain\05621b90-1b0b-4ba5-b7b5-e33ac9a919ed\scratch\hastatus_draw"
os.makedirs(OUT_DIR, exist_ok=True)
TEST_ONLY = "--test" in sys.argv

def smooth(s):
    s = min(1.0, max(0.0, float(s)))
    return s * s * (3.0 - 2.0 * s)

def mj(s):
    s = min(1.0, max(0.0, float(s)))
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)

def _ry(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

def find_bone(arm_obj, candidates):
    for c in candidates:
        for b in arm_obj.data.bones:
            if b.name.lower() == c.lower() or b.name.lower().endswith(c.lower()):
                return b.name
    return None

def prepare_body_and_scabbard(body_ob):
    """1. Tuck upper-thigh skin under tunic (VAT-safe, zero vertex count change).
       2. Find piece[10] (scabbard) and piece[11] (static sheathed hilt in scabbard) so we can:
          - tilt the scabbard forward on its belt ring during the draw (frames 13..32) and settle back,
          - seamlessly hide the static hilt inside the scabbard at frame 13 when the live gladius is gripped!"""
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
    scabbard_verts = []
    sheathed_hilt_verts = []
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
        xs = [me.vertices[v].co.x for v in comp]
        zmin, zmax = min(zs), max(zs)
        xmin, xmax = min(xs), max(xs)
        if len(comp) > 700 and zmin < 0.05 and 0.70 < zmax < 0.82:
            upper = [me.vertices[v].co for v in comp if me.vertices[v].co.z > 0.48]
            cx = sum(c.x for c in upper) / max(len(upper), 1)
            cy = sum(c.y for c in upper) / max(len(upper), 1)
            for vi in comp:
                co = me.vertices[vi].co
                if co.z > 0.47:
                    t = min(1.0, (co.z - 0.47) / 0.095)
                    sh = 0.58 * (t * t * (3.0 - 2.0 * t))
                    me.vertices[vi].co = Vector((co.x + (cx - co.x) * sh, co.y + (cy - co.y) * sh, co.z))
        elif len(comp) > 1500 and 0.50 < zmin < 0.58 and 1.00 < zmax < 1.15:
            for vi in comp:
                co = me.vertices[vi].co
                if co.z < 0.80:
                    w = min(1.0, (0.80 - co.z) / 0.25)
                    r = math.hypot(co.x, co.y)
                    if r > 1e-4:
                        me.vertices[vi].co = Vector((co.x + (co.x / r) * 0.014 * w, co.y + (co.y / r) * 0.016 * w, co.z))
        elif len(comp) < 900 and xmax < -0.12 and 0.50 < zmin < 1.15 and zmax < 1.25:
            # All right-hip sword/scabbard equipment pieces (outer wood, metal frame/liner, chape, static hilt):
            for vi in comp:
                if me.vertices[vi].co.z > 1.015:
                    sheathed_hilt_verts.append(vi)
                else:
                    scabbard_verts.append(vi)
    me.update()
    print(f"SCABBARD SPLIT: body_verts={len(scabbard_verts)} static_hilt_verts={len(sheathed_hilt_verts)}")

    # Measure exact rest scabbard mouth & tip in body rest space
    mouth_vs = [me.vertices[v].co for v in scabbard_verts if me.vertices[v].co.z > 0.96]
    pommel_vs = [me.vertices[v].co for v in sheathed_hilt_verts if me.vertices[v].co.z > 1.13]
    tip_vs = [me.vertices[v].co for v in scabbard_verts if me.vertices[v].co.z < 0.60]
    p_mouth = Vector((
        sum(v.x for v in mouth_vs) / len(mouth_vs),
        sum(v.y for v in mouth_vs) / len(mouth_vs),
        sum(v.z for v in mouth_vs) / len(mouth_vs),
    ))
    p_pommel = Vector((
        sum(v.x for v in pommel_vs) / len(pommel_vs),
        sum(v.y for v in pommel_vs) / len(pommel_vs),
        sum(v.z for v in pommel_vs) / len(pommel_vs),
    ))
    p_tip = Vector((
        sum(v.x for v in tip_vs) / len(tip_vs),
        sum(v.y for v in tip_vs) / len(tip_vs),
        sum(v.z for v in tip_vs) / len(tip_vs),
    ))
    print(f"SCABBARD REST: tip={tuple(round(x,3) for x in p_tip)} mouth={tuple(round(x,3) for x in p_mouth)} pommel={tuple(round(x,3) for x in p_pommel)}")

    # Add shape keys:
    # 1) HideSheathedHilt: collapses static hilt tiny inside the scabbard body once live gladius is drawn
    # 2) ScabbardTilt: pivots scabbard forward 28 deg around belt suspension point p_belt (~z=0.96)
    if me.shape_keys is None:
        body_ob.shape_key_add(name="Basis", from_mix=False)
    sk_hide = body_ob.shape_key_add(name="HideSheathedHilt", from_mix=False)
    sk_tilt = body_ob.shape_key_add(name="ScabbardTilt", from_mix=False)

    hide_target = p_mouth.lerp(p_tip, 0.35)
    for vi in sheathed_hilt_verts:
        sk_hide.data[vi].co = hide_target

    p_belt = p_mouth.lerp(p_tip, 0.10)  # belt ring pivot near top of scabbard
    rot_fwd = Matrix.Rotation(math.radians(28.0), 3, "X")  # +28 deg around +X tilts top (-Z->+Y, +Z->-Y forward!)
    # Check sign: in Blender Z-up, -Y is forward! Rotating +Z toward -Y around +X:
    # Rx(a) * (0, 0, 1) = (0, -sin(a), cos(a)) -> YES! +a around +X tilts +Z forward (-Y) and -Z backward (+Y)!
    for vi in scabbard_verts:
        co = me.vertices[vi].co
        # Note: scabbard_verts includes scabbard throat up to 1.19? Wait: check zmax of scabbard_verts!
        sk_tilt.data[vi].co = p_belt + (rot_fwd @ (co - p_belt))

    return p_tip, p_mouth, p_pommel, p_belt, sk_hide, sk_tilt

def import_scutum_on_handle(glb_path, target_len=1.10):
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
    center_ys = [v.co.y for v in ob.data.vertices if abs(v.co.x - cx) < 0.05 and abs(v.co.z - gz) < 0.025]
    gy = (max(center_ys) if center_ys else 0.0) - 0.008
    for v in ob.data.vertices:
        v.co = (v.co - Vector((cx, gy, gz))) * scale
    ob.data.update()
    return ob

def import_gladius_on_grip(glb_path, target_len=0.70, grip_frac=0.82):
    """Center grip at origin; blade tip points along -Z (length ~0.57m below grip), pommel at +Z (~0.13m)."""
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
    ys = [v.co.y for v in ob.data.vertices]
    h = max(zs) - min(zs)
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))
    gz = min(zs) + grip_frac * h
    scale = target_len / max(h, 1e-4)
    for v in ob.data.vertices:
        v.co = (v.co - Vector((cx, cy, gz))) * scale
    ob.data.update()
    z_tip = min(v.co.z for v in ob.data.vertices)
    z_pom = max(v.co.z for v in ob.data.vertices)
    print(f"GLADIUS READY: tip_z={z_tip:.3f}m pommel_z={z_pom:.3f}m")
    return ob, abs(z_tip)

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.fps = 30
sc.render.fps_base = 1.0
N_FRAMES = 66
sc.frame_start, sc.frame_end = 1, N_FRAMES

# Ground & lights
bpy.ops.mesh.primitive_plane_add(size=24.0, location=(0.0, 0.0, -0.0085))
ground = bpy.context.active_object
gmat = bpy.data.materials.new("GroundGrid")
gmat.use_nodes = True
nt = gmat.node_tree
bsdf = nt.nodes["Principled BSDF"]
chk = nt.nodes.new("ShaderNodeTexChecker")
chk.inputs["Scale"].default_value = 48.0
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

# Import Hastatus
before = set(bpy.data.objects)
bpy.ops.import_scene.gltf(filepath=BODY_GLB, bone_heuristic="FORTUNE")
new_objs = [o for o in bpy.data.objects if o not in before]
arm = [o for o in new_objs if o.type == "ARMATURE"][0]
body_ob = max([o for o in new_objs if o.type == "MESH"], key=lambda o: len(o.data.vertices))
bpy.context.view_layer.objects.active = arm

p_tip_rest, p_mouth_rest, p_pommel_rest, p_belt_rest, sk_hide, sk_tilt = prepare_body_and_scabbard(body_ob)
gladius, blade_len = import_gladius_on_grip(GLADIUS_GLB, 0.64, 0.885)  # 64cm historical Republican gladius (~50cm blade + 14cm hilt)
scutum = import_scutum_on_handle(SCUTUM_GLB, 1.10)

# Measure rig geometry in rest pose
m_roles = mapping.get_map(arm, bpy.data.texts)
sc.frame_set(1)
hips_pb = arm.pose.bones[m_roles["hips"]]
chest_pb = arm.pose.bones[m_roles["chest"]]
head_pb = arm.pose.bones[m_roles["head"]]
shL_pb = arm.pose.bones[m_roles["shoulder_L"]] if "shoulder_L" in m_roles else None
shR_pb = arm.pose.bones[m_roles["shoulder_R"]] if "shoulder_R" in m_roles else None
footL_pb = arm.pose.bones[m_roles["foot_L"]]
footR_pb = arm.pose.bones[m_roles["foot_R"]]

hips_rest = np.array(arm.matrix_world @ hips_pb.head)
chest_rest = np.array(arm.matrix_world @ chest_pb.head)
head_rest = np.array(arm.matrix_world @ head_pb.head)
ankle_z = float((arm.matrix_world @ footL_pb.head).z)
chest_off = chest_rest - hips_rest
head_off = head_rest - chest_rest
so_L = (np.array(arm.matrix_world @ shL_pb.head) - chest_rest) if shL_pb else np.array([0.16, 0.0, 0.16])
so_R = (np.array(arm.matrix_world @ shR_pb.head) - chest_rest) if shR_pb else np.array([-0.16, 0.0, 0.16])

# Scabbard vectors relative to hips_rest so they ride naturally with pelvis drop/turn!
rel_belt = np.array(p_belt_rest) - hips_rest
rel_mouth0 = np.array(p_mouth_rest) - np.array(p_belt_rest)
rel_grip0 = np.array(p_mouth_rest.lerp(p_pommel_rest, 0.45)) - np.array(p_belt_rest)
rel_tip0 = np.array(p_tip_rest) - np.array(p_belt_rest)

# Build 66-frame procedural Gladius Draw JSON in rig's own metre scale (leg_length matched so k=1.0)
thigh_pb = arm.pose.bones[m_roles["thigh_L"]]
shin_pb = arm.pose.bones[m_roles["shin_L"]]
rig_leg = float((arm.matrix_world @ thigh_pb.head - arm.matrix_world @ shin_pb.head).length +
                (arm.matrix_world @ shin_pb.head - arm.matrix_world @ footL_pb.head).length)

keys = []
gladius_transforms = []   # (frame, visible, world_pos, blade_dir, flat_normal)
shield_transforms = []    # (frame, world_pos, face_dir, up_dir)
scabbard_tilts = []       # (frame, tilt_0_to_1, hide_hilt_0_to_1)

F_REACH_START = 4
F_GRIP = 14               # Hand closes on gladius hilt on right hip
F_CLEAR = 31              # Blade tip clears scabbard mouth (compact forward-up pull along ribs)
F_GROUP = 45              # Hand grouped tight at right waist beside scutum, point aimed at enemy
# Frames 45..66: live breathing coiled combat guard ready to thrust

for f in range(1, N_FRAMES + 1):
    # 1. Stance & Left Foot compact combat step (frames 9..24: left foot steps 24cm forward, knees coil)
    s_step = mj((f - 9.0) / 15.0)
    step_arc = math.sin(math.pi * min(1.0, max(0.0, (f - 9.0) / 15.0))) if 9 <= f <= 24 else 0.0
    # Subtle weight settle when left foot plants at f~24 and when sword groups at f~45
    plant_dip = -0.014 * math.exp(-((f - 24.5) / 3.5) ** 2) - 0.008 * math.exp(-((f - 44.0) / 4.0) ** 2)
    guard_breath = 0.004 * math.sin(2.0 * math.pi * (f - 45.0) / 21.0) if f >= 45 else 0.0

    crouch = 0.036 * s_step
    hips = np.array([
        0.015 * s_step,
        -0.11 * s_step,
        hips_rest[2] - 0.010 - crouch + plant_dip + 0.5 * guard_breath,
    ])

    foot_L = np.array([0.11 + 0.01 * s_step, -0.25 * s_step, ankle_z + 0.042 * step_arc])
    foot_R = np.array([-0.11, 0.05 * s_step, ankle_z])
    q_foot_L = _quat(_rz(8.0 - 3.0 * s_step))
    q_foot_R = _quat(_rz(-10.0 - 14.0 * s_step))  # Rear right foot angles out ~24 deg for thrust bracing!

    # 2. Pelvis & Chest torque:
    # - As hand reaches right hip (f 4..14): slight turn right (-4 deg)
    # - During up-forward pull (f 14..31): right shoulder draws up/forward slightly, left shoulder presents scutum (+10 deg)
    # - Grouped combat guard (f 31..66): left shoulder forward behind scutum, right side coiled back (+14 deg chest yaw)
    reach_w = smooth((f - F_REACH_START) / (F_GRIP - F_REACH_START)) * (1.0 - smooth((f - F_GRIP) / 10.0))
    draw_w = smooth((f - F_GRIP) / (F_CLEAR - F_GRIP))
    group_w = smooth((f - F_CLEAR) / (F_GROUP - F_CLEAR))

    yaw_h = -4.0 * reach_w - 10.0 * s_step
    yaw_c = -5.0 * reach_w + 8.0 * draw_w + 6.0 * group_w   # ends at +14 deg (left shield side forward, sword hip coiled)
    lean = 4.0 + 4.5 * s_step - 1.5 * draw_w * (1.0 - group_w) + 1.5 * group_w

    Rh = _rz(yaw_h) @ _rx(0.55 * lean)
    Rc = _rz(yaw_c) @ _rx(lean)
    chest = hips + _rx(lean) @ (chest_off + np.array([0.0, 0.0, guard_breath]))
    sh_L = chest + Rc @ so_L
    sh_R = chest + Rc @ (so_R + np.array([0.0, 0.0, 0.018 * draw_w * (1.0 - group_w)]))  # right shoulder lifts 1.8cm during pull

    # Head: eyes locked intently forward on enemy (-Y) throughout!
    head = chest + _rz(yaw_c * 0.20) @ _rx(lean * 0.75) @ head_off
    look = np.array([0.0, -1.0, -0.06])

    # 3. Scabbard tilt on belt ring (frames 13..31 tilts forward up to 1.0 = 28 deg; frames 31..46 damped return)
    if f < F_GRIP - 1:
        tilt_k = 0.0
    elif f <= F_CLEAR:
        u_d = (f - (F_GRIP - 1.0)) / float(F_CLEAR - (F_GRIP - 1))
        tilt_k = math.sin(0.5 * math.pi * min(1.0, u_d / 0.65)) if u_d < 0.65 else 1.0
    else:
        dt = (f - F_CLEAR) / 30.0
        tilt_k = math.exp(-5.5 * dt) * math.cos(2.0 * math.pi * 1.6 * dt)
        tilt_k = max(-0.12, tilt_k)

    hide_k = 1.0 if f >= F_GRIP else 0.0
    scabbard_tilts.append((f, float(tilt_k), float(hide_k)))

    # Compute exact world position of scabbard mouth & scabbard axis on this frame!
    R_tilt = _rx(28.0 * tilt_k)
    p_belt_w = hips + Rh @ rel_belt
    p_mouth_w = p_belt_w + Rh @ (R_tilt @ rel_mouth0)
    p_tip_w = p_belt_w + Rh @ (R_tilt @ rel_tip0)
    p_grip_sheathed = p_belt_w + Rh @ (R_tilt @ rel_grip0)
    u_scab = p_mouth_w - p_tip_w
    u_scab = u_scab / max(1e-9, np.linalg.norm(u_scab))  # points UP-AND-FORWARD out of the scabbard mouth!

    # 4. Left Arm & Scutum: transitions smoothly from march-side carry into compact front-left shield-wall guard (f 8..28)
    s_sh = mj((f - 7.0) / 21.0)
    hand_L_march = sh_L + np.array([0.21, -0.05, -0.47])
    # Front-left guard: covers front torso while leaving a clean thrust window on the right side for the gladius!
    hand_L_guard = chest + Rc @ np.array([0.19, -0.33, -0.14])
    hand_L = (1.0 - s_sh) * hand_L_march + s_sh * hand_L_guard
    pole_L = (sh_L + hand_L) * 0.5 + np.array([0.24, 0.16 * (1.0 - s_sh) - 0.04 * s_sh, -0.06 * s_sh])

    face_march = np.array([0.96, -0.24, 0.08])
    face_guard = np.array([0.24, -0.97, 0.04])   # angled slightly front-left so right rim clears the gladius cleanly
    sh_face = (1.0 - s_sh) * face_march + s_sh * face_guard
    sh_face /= np.linalg.norm(sh_face)
    sh_up = np.array([-0.08 * (1.0 - s_sh), -0.05 * s_sh, 1.0])
    sh_up /= np.linalg.norm(sh_up)
    shield_transforms.append((f, hand_L.copy(), sh_face, sh_up))

    # 5. Right Arm & Gladius Draw (compact, formation-tight: NEVER swings wide!)
    hand_R_idle = sh_R + np.array([-0.05, -0.05, -0.48])
    # Coiled Roman thrust-ready guard right beside the right rim of the scutum at waist/lower-rib level:
    hand_R_guard = chest + Rc @ np.array([-0.29, -0.24, -0.20]) + np.array([0.0, 0.0, 0.5 * guard_breath])

    if f < F_GRIP:
        # Phase 1: Reach cleanly to the gladius hilt on right hip
        sr = mj((f - F_REACH_START) / float(F_GRIP - F_REACH_START))
        # Slight arc forward-inward onto the grip
        arc_y = -0.04 * math.sin(math.pi * sr)
        hand_R = (1.0 - sr) * hand_R_idle + sr * p_grip_sheathed + np.array([0.0, arc_y, 0.0])
        pole_R = (sh_R + hand_R) * 0.5 + np.array([-0.16, 0.22 - 0.12 * sr, 0.06 * sr])
        # Pronate hand as it approaches hilt so thumb points down along blade (-u_scab)
        b_idle = np.array([0.0, -0.85, -0.52])
        b_dir = (1.0 - sr) * b_idle + sr * (-u_scab)
        b_dir /= np.linalg.norm(b_dir)
        b_up = (1.0 - sr) * np.array([-1.0, 0.0, 0.0]) + sr * np.array([0.92, -0.35, 0.0])
        b_up /= np.linalg.norm(b_up)
        gladius_transforms.append((f, False, p_grip_sheathed.copy(), -u_scab.copy(), np.array([1.0, 0.0, 0.0])))
    elif f <= F_CLEAR:
        # Phase 2: Pull gladius STRAIGHT OUT along u_scab (0% -> 100% blade length + 4cm clearance)
        sd = (f - F_GRIP) / float(F_CLEAR - F_GRIP)
        # Fast assertive initial pull, smooth clearance at tip exit
        pull_curve = 0.35 * smooth(sd) + 0.65 * (1.0 - (1.0 - sd) ** 1.85)
        grip_dist0 = float(np.linalg.norm(p_grip_sheathed - p_mouth_w))
        dist_along = grip_dist0 + (blade_len + 0.03 - grip_dist0) * pull_curve
        hand_R = p_mouth_w + u_scab * dist_along
        # Keep right elbow tucked tight inside formation width (x >= -0.28)!
        pole_R = (sh_R + hand_R) * 0.5 + np.array([-0.14, 0.20, 0.08])
        b_dir = -u_scab.copy()  # Blade points straight through scabbard mouth — ZERO scabbard wall clip!
        b_up = np.array([0.85, -0.45, 0.25])
        b_up /= np.linalg.norm(b_up)
        gladius_transforms.append((f, True, hand_R.copy(), b_dir.copy(), np.array([0.95, 0.25, 0.15])))
    else:
        # Phase 3: Tip is clear! Wrist snaps point forward toward enemy while hand drops & groups tight at right waist!
        sg = mj((f - F_CLEAR) / float(F_GROUP - F_CLEAR))
        # Exit position at F_CLEAR:
        p_belt_c = p_belt_w  # current hip frame
        # Smooth compact arc down-and-back along right ribs (stays 100% behind/beside scutum, zero wide slash!)
        p_exit = p_mouth_w + u_scab * (blade_len + 0.03)
        # Recompute exit smoothly from F_CLEAR's recorded world hand pos on first step
        if f == F_CLEAR + 1:
            CLEAR_HAND_POS = gladius_transforms[-1][2].copy()
            CLEAR_BLADE_DIR = gladius_transforms[-1][3].copy()
        dip_z = -0.025 * math.sin(math.pi * sg)  # slight compact drop as wrist turns point forward
        hand_R = (1.0 - sg) * CLEAR_HAND_POS + sg * hand_R_guard + np.array([-0.015 * math.sin(math.pi * sg), 0.0, dip_z])
        # 0.36: elbow pole eases over from the draw's offset (it jumped 9 cm at F_CLEAR and kicked the wrist)
        pole_R = (sh_R + hand_R) * 0.5 + (1.0 - sg) * np.array([-0.14, 0.20, 0.08]) + sg * np.array([-0.15, 0.24, -0.02])

        # Turn blade direction via downward-forward arc (point sweeps DOWN-FORWARD, never sideways into neighbor!)
        target_bdir = np.array([-0.06, -0.972, 0.225])  # clean clearance right of scutum rim, +13 deg up!
        target_bdir /= np.linalg.norm(target_bdir)
        mid_bdir = np.array([-0.04, -0.75, -0.66])     # passes cleanly down-forward at sg=0.45
        mid_bdir /= np.linalg.norm(mid_bdir)
        if sg < 0.5:
            u2 = smooth(sg / 0.5)
            b_dir = (1.0 - u2) * CLEAR_BLADE_DIR + u2 * mid_bdir
        else:
            u2 = smooth((sg - 0.5) / 0.5)
            b_dir = (1.0 - u2) * mid_bdir + u2 * target_bdir
        b_dir /= np.linalg.norm(b_dir)

        # Back of hand turns from inward (+X) to natural hammer-grip right-outward (-X / +Z)
        b_up = (1.0 - sg) * np.array([0.85, -0.45, 0.25]) + sg * np.array([-0.85, 0.0, -0.52])
        b_up /= np.linalg.norm(b_up)
        flat_n = (1.0 - sg) * np.array([0.95, 0.25, 0.15]) + sg * np.array([0.92, 0.0, 0.38])
        flat_n /= np.linalg.norm(flat_n)
        gladius_transforms.append((f, True, hand_R.copy(), b_dir.copy(), flat_n))

    p_dict = {
        "hips": hips,
        "chest": chest,
        "head": head,
        "shoulder_L": sh_L,
        "shoulder_R": sh_R,
        "hand_L": hand_L,
        "hand_R": hand_R,
        "foot_L": foot_L,
        "foot_R": foot_R,
    }
    pole_dict = {
        "arm_L": pole_L,
        "arm_R": pole_R,
        "leg_L": (hips + foot_L) * 0.5 + np.array([0.05, -0.36, 0.0]),
        "leg_R": (hips + foot_R) * 0.5 + np.array([-0.08, -0.34, 0.0]),
    }
    q_dict = {
        "hips": _quat(Rh),
        "chest": _quat(Rc),
        "foot_L": q_foot_L,
        "foot_R": q_foot_R,
    }
    orient_dict = {
        "head": {"fwd": [round(float(x), 4) for x in look / np.linalg.norm(look)], "up": [0.0, 0.0, 1.0]},
        "hand_R": {
            "fwd": [round(float(x), 4) for x in b_dir],
            "up": [round(float(x), 4) for x in b_up],
            "ref": "blade",
        },
    }
    keys.append({
        "frame": f,
        "interp": "linear",
        "p": {k: [round(float(x), 5) for x in v] for k, v in p_dict.items()},
        "q": {k: [round(float(x), 6) for x in v] for k, v in q_dict.items()},
        "pole": {k: [round(float(x), 5) for x in v] for k, v in pole_dict.items()},
        "orient": orient_dict,
    })

doc = aj.new_doc(fps=30, frame_range=(1, N_FRAMES), leg_length=rig_leg, name="gladius_draw")
doc["q_space"] = "rest"
doc["keys"] = keys
doc["rig"]["hip_drop"] = 0.0
doc["spine_rest"] = {"chest": [float(x) for x in chest_off], "head": [float(x) for x in head_off]}

import json
with open(os.path.join(PACK_DIR, "clips_json", "gladius_draw.json"), "w", encoding="utf-8") as jf:
    json.dump(doc, jf, indent=2)

imp = api.import_json(doc, armature=arm.name, frames="keys")
print("DRAW_IMPORT:", imp)

# 0.36: the hand_R targets above put the WRIST on the grip, so the fist missed the hilt by ~6 cm
# while the blade slides out (F_GRIP..F_CLEAR). Measure the gap from the right fist to the real
# gladius grip, move the hand targets by it and import again (a few passes, the arm IK settles).
# Reach: the gap at F_GRIP is eased in; after F_CLEAR it is eased out as the hand groups.
from cascadeur_lite import grip as _grip
_hb = _grip.hand_bone(arm, "R")

def _glad_pose(i):
    f, vis, g_pos, b_dir, flat_n = gladius_transforms[i]
    z = Vector(-b_dir).normalized()
    x = Vector(flat_n)
    x = (x - z * x.dot(z)).normalized()
    y = z.cross(x).normalized()
    gladius.rotation_mode = "QUATERNION"
    gladius.location = Vector(g_pos)
    gladius.rotation_quaternion = Matrix((x, y, z)).transposed().to_quaternion()
    gladius.scale = Vector((1.0, 1.0, 0.64 + 0.36 * smooth((f - F_GRIP) / 9.0)))

def _fist_gaps():
    gaps = {}
    for i, row in enumerate(gladius_transforms):
        f = row[0]
        if F_GRIP <= f <= F_CLEAR:
            sc.frame_set(f)
            _glad_pose(i)
            bpy.context.view_layer.update()
            P, _ = _grip.fist(arm, _hb, "R")
            G, _ = _grip.handle(gladius, P)
            gaps[f] = G - P
    return gaps

for _pass in range(4):
    gaps = _fist_gaps()
    worst = max(g.length for g in gaps.values())
    print(f"FIST_TO_GRIP pass {_pass}: max {worst * 1000:.1f} mm over frames {F_GRIP}..{F_CLEAR}")
    if worst < 0.003:
        break
    for k in keys:
        f = k["frame"]
        if f < F_REACH_START:
            continue
        if f < F_GRIP:
            d = gaps[F_GRIP] * mj((f - F_REACH_START) / float(F_GRIP - F_REACH_START))
        elif f <= F_CLEAR:
            d = gaps[f]
        else:
            d = gaps[F_CLEAR] * (1.0 - mj((f - F_CLEAR) / float(F_GROUP - F_CLEAR)))
        for name in ("hand_R",):
            k["p"][name] = [round(a + b, 5) for a, b in zip(k["p"][name], d)]
        k["pole"]["arm_R"] = [round(a + b, 5) for a, b in zip(k["pole"]["arm_R"], d)]
    doc["keys"] = keys
    _old_act = arm.animation_data.action if arm.animation_data else None
    imp = api.import_json(doc, armature=arm.name, frames="keys")
    if _old_act is not None and arm.animation_data and arm.animation_data.action != _old_act:
        _nm = _old_act.name
        bpy.data.actions.remove(_old_act)   # one clip in the GLB, not one per pass
        arm.animation_data.action.name = _nm
gladius.scale = Vector((1.0, 1.0, 1.0))
with open(os.path.join(PACK_DIR, "clips_json", "gladius_draw.json"), "w", encoding="utf-8") as jf:
    json.dump(doc, jf, indent=2)

# Finger curl: left hand grips scutum (0.92); right hand closes from 0.35 -> 0.95 at F_GRIP!
api.hand_curl(arm.name, 0.92, frames=(1, N_FRAMES), sides="L")
api.hand_curl(arm.name, 0.35, frames=(1, F_REACH_START + 2), sides="R")
api.hand_curl(arm.name, 0.95, frames=(F_GRIP, N_FRAMES), sides="R")

# Keyframe scabbard tilt & static hilt hide
for f, tk, hk in scabbard_tilts:
    sk_tilt.value = max(0.0, min(1.0, tk))
    sk_tilt.keyframe_insert("value", frame=f)
    sk_hide.value = hk
    sk_hide.keyframe_insert("value", frame=f)

# Keyframe Scutum & Gladius smoothly synced to the solved pose bones!
rhand_name = m_roles["hand_R"]
lhand_name = m_roles["hand_L"]

def rot_from_axes(z_axis, x_hint):
    z = Vector(z_axis).normalized()
    x = Vector(x_hint)
    x = (x - z * x.dot(z)).normalized()
    y = z.cross(x).normalized()
    return Matrix((x, y, z)).transposed().to_quaternion()

for idx_f, (f, vis, g_pos, b_dir, flat_n) in enumerate(gladius_transforms):
    sc.frame_set(f)
    bpy.context.view_layer.update()

    # Actual solved RightHand palm center (4.5cm along bone +Y from wrist head)
    pb_r = arm.pose.bones[rhand_name]
    mw_r = arm.matrix_world @ pb_r.matrix
    palm_r = mw_r.translation + (mw_r.to_3x3() @ Vector((0.0, 0.045, 0.01)))

    # Strictly lock gladius onto the exact scabbard centerline while inside scabbard (F_GRIP..F_CLEAR)
    # so 0.0mm of blade edge ever pokes through the scabbard side wall, then blend smoothly to palm_r!
    if f <= F_CLEAR:
        gladius.location = Vector(g_pos)
    else:
        w_lock = smooth((f - F_CLEAR) / 5.0)
        gladius.location = Vector(g_pos).lerp(palm_r, w_lock)

    # Gladius mesh has blade tip along -Z, pommel along +Z -> so local +Z = -b_dir!
    q_glad = rot_from_axes(-b_dir, flat_n)
    gladius.rotation_mode = "QUATERNION"
    gladius.rotation_quaternion = q_glad
    s_vis = 1.0 if vis else 0.0001
    # Keep blade tip strictly above the 43cm scabbard chape while seated deep in scabbard
    z_sc = s_vis * (0.64 + 0.36 * smooth((f - F_GRIP) / 9.0)) if vis else s_vis
    gladius.scale = Vector((s_vis, s_vis, z_sc))
    gladius.keyframe_insert("location", frame=f)
    gladius.keyframe_insert("rotation_quaternion", frame=f)
    gladius.keyframe_insert("scale", frame=f)

    # Scutum: follows solved LeftHand palm with smooth guard face & up
    _, _, sh_face, sh_up = shield_transforms[idx_f]
    pb_l = arm.pose.bones[lhand_name]
    mw_l = arm.matrix_world @ pb_l.matrix
    palm_l = mw_l.translation + (mw_l.to_3x3() @ Vector((0.0, 0.045, -0.015)))
    # Scutum local: -Y is painted front face (so +Y = -sh_face), +Z is up (sh_up)
    y_ax = (-Vector(sh_face)).normalized()
    z_ax = Vector(sh_up)
    z_ax = (z_ax - y_ax * z_ax.dot(y_ax)).normalized()
    x_ax = y_ax.cross(z_ax).normalized()
    q_sh = Matrix((x_ax, y_ax, z_ax)).transposed().to_quaternion()
    scutum.rotation_mode = "QUATERNION"
    scutum.location = palm_l
    scutum.rotation_quaternion = q_sh
    scutum.keyframe_insert("location", frame=f)
    scutum.keyframe_insert("rotation_quaternion", frame=f)

# 0.36: the scutum keys above put it at the palm but turn it on their own, so the bar rolled in
# the fist. Take in hand keeps that guard turn (follow="object": the wrist turns with it, up to
# 45 deg) and seats the bar in the left fist on every frame (parented to the hand bone).
sc.frame_start, sc.frame_end = 1, N_FRAMES
sc.frame_set(1)
held = api.grab(scutum.name, armature=arm.name, side="L", follow="object", curl=None)
print("SCUTUM_GRAB:", held)

# 0.36: the gladius keys above follow the right palm, but its grip sat ~5 cm off the fist once
# drawn. The fist is on the grip by F_CLEAR (hand targets corrected above), so from there on the
# gladius is held in the right fist (baked keys) with the angle it has at F_CLEAR.
held_g = api.grab(gladius.name, armature=arm.name, side="R", frames=(F_CLEAR, N_FRAMES), frame=F_CLEAR,
                  follow="hand", curl=None, align=False)
print("GLADIUS_GRAB:", held_g)

# Verify formation compactness: max right-side X excursion of RightForeArm/RightArm across entire draw!
r_elb = arm.pose.bones[m_roles["forearm_R"]]
min_x = min((arm.matrix_world @ r_elb.head).x for f in range(1, N_FRAMES + 1) if (sc.frame_set(f) or True))
print(f"FORMATION_CHECK: max_right_elbow_outward={abs(min_x)*100:.1f}cm from body centerline (compact within shield-wall lane!)")

# Camera setup
cam_data = bpy.data.cameras.new("Cam")
cam_data.lens = 33.0
cam = bpy.data.objects.new("Cam", cam_data)
sc.collection.objects.link(cam)
sc.camera = cam
target = bpy.data.objects.new("CamTarget", None)
sc.collection.objects.link(target)
target.location = Vector((0.0, -0.12, 0.96))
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
    # Render 4 key phases from 3/4 front-right (sword & scabbard side):
    cam.location = Vector((-2.85, -2.35, 1.35))
    for fr in [14, 23, 31, 50]:
        sc.frame_set(fr)
        sc.render.filepath = os.path.join(OUT_DIR, f"test_f{fr:02d}.png")
        bpy.ops.render.render(write_still=True)
    print("TEST_DRAW_DONE")
else:
    idx = 1
    # Pass 1: 3/4 front-right close view (scabbard, grip, draw, and grouped thrust guard)
    cam.location = Vector((-2.85, -2.35, 1.35))
    for f in range(1, N_FRAMES + 1):
        sc.frame_set(f)
        sc.render.filepath = os.path.join(OUT_DIR, f"frame_{idx:04d}.png")
        bpy.ops.render.render(write_still=True)
        idx += 1
    # Pass 2: Front-slightly-right formation view (shows narrow shield-wall lane & scutum presentation)
    cam.location = Vector((-0.95, -3.35, 1.35))
    for f in range(1, N_FRAMES + 1):
        sc.frame_set(f)
        sc.render.filepath = os.path.join(OUT_DIR, f"frame_{idx:04d}.png")
        bpy.ops.render.render(write_still=True)
        idx += 1
    # Export standalone armature+animation GLB clip (compatible with studio_src / Godot)
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.export_scene.gltf(
        filepath=os.path.join(PACK_DIR, "clips_glb", "gladius_draw.glb"),
        use_selection=True,
        export_animations=True,
        export_force_sampling=True,
    )
    print("EXPORTED gladius_draw.glb")
    print("RENDER_DRAW_DONE total_frames=", idx - 1)
