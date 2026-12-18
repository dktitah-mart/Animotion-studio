import os
import sys
import json
import math
from collections import defaultdict, deque
import bpy
from mathutils import Vector

# 0.36: the add-on from this repository (cascader-lite), which has api.grab ("Take in hand")
REPO = os.environ.get("CASCADEUR_LITE_REPO") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO)
from cascadeur_lite import api

GAME = r"C:\Users\Admin\Documents\RomeVSKarfagen"
BODY_GLB = os.path.join(GAME, "models", "studio_src", "mh_roman_1", "body.glb")
# 0.36: no game folder on this machine -> the copies in hastatus_anim_pack/props
_PROPS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "props")
BODY_GLB = BODY_GLB if os.path.exists(BODY_GLB) else os.path.join(_PROPS, "body.glb")
PACK_DIR = r"C:\Users\Admin\Documents\hastatus_anim_pack"
os.makedirs(os.path.join(PACK_DIR, "clips_glb"), exist_ok=True)
os.makedirs(os.path.join(PACK_DIR, "clips_json"), exist_ok=True)

MARCH_KIT = [
    {"kg": 6.5, "where": "torso"},
    {"kg": 2.0, "where": "head"},
    {"kg": 6.5, "where": "hand_L"},
    {"kg": 1.8, "where": "belt"},
    {"kg": 1.5, "where": "feet"},
]

def fix_thigh_under_tunic(body_ob):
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
        if len(comp) > 700 and zmin < 0.05 and 0.70 < zmax < 0.82:
            upper = [me.vertices[v].co for v in comp if me.vertices[v].co.z > 0.48]
            cx = sum(c.x for c in upper) / max(len(upper), 1)
            cy = sum(c.y for c in upper) / max(len(upper), 1)
            for vi in comp:
                co = me.vertices[vi].co
                if co.z > 0.47:
                    t = min(1.0, (co.z - 0.47) / 0.095)
                    shrink = 0.58 * (t * t * (3.0 - 2.0 * t))
                    me.vertices[vi].co = Vector((
                        co.x + (cx - co.x) * shrink,
                        co.y + (cy - co.y) * shrink,
                        co.z,
                    ))
        elif len(comp) > 1500 and 0.50 < zmin < 0.58 and 1.00 < zmax < 1.15:
            for vi in comp:
                co = me.vertices[vi].co
                if co.z < 0.80:
                    w = min(1.0, (0.80 - co.z) / 0.25)
                    r = math.hypot(co.x, co.y)
                    if r > 1e-4:
                        me.vertices[vi].co = Vector((
                            co.x + (co.x / r) * 0.014 * w,
                            co.y + (co.y / r) * 0.016 * w,
                            co.z,
                        ))
    me.update()

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.fps = 30
sc.render.fps_base = 1.0

# 1. Export VAT-safe body.glb (exact 23474 vertices, upper-thigh tucked under tunic)
bpy.ops.import_scene.gltf(filepath=BODY_GLB)
arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
body_ob = max([o for o in bpy.data.objects if o.type == "MESH"], key=lambda o: len(o.data.vertices))
v_orig = len(body_ob.data.vertices)
fix_thigh_under_tunic(body_ob)
assert len(body_ob.data.vertices) == v_orig
bpy.ops.export_scene.gltf(
    filepath=os.path.join(PACK_DIR, "clips_glb", "body_vat_safe.glb"),
    export_animations=False,
    export_yup=True,
)
print(f"EXPORTED body_vat_safe.glb (verts={len(body_ob.data.vertices)})")

# 2. Export game-ready in_place march walk GLB + JSON
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.fps = 30
sc.render.fps_base = 1.0
bpy.ops.import_scene.gltf(filepath=BODY_GLB, bone_heuristic="FORTUNE")
arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
bpy.context.view_layer.objects.active = arm

res_ip = api.walk(
    arm.name,
    in_place=True,
    cycles=1,
    cycle_s=0.98,
    step_m=0.66,
    load=MARCH_KIT,
    overlap=0.45,
    variation=0.0,
    props=False,
    fist=0.0,
    live={"pelvis": 1.15, "trunk": 1.35, "arms": 1.15, "head": 1.0},
    shield_carry="side",
)
fs, fe = res_ip["doc"]["frame_range"]
sc.frame_start, sc.frame_end = fs, fe
api.hand_curl(arm.name, 0.92, frames=(fs, fe), sides="L")
api.hand_curl(arm.name, 0.60, frames=(fs, fe), sides="R")

with open(os.path.join(PACK_DIR, "clips_json", "walk_march_inplace.json"), "w", encoding="utf-8") as jf:
    json.dump(res_ip["doc"], jf, indent=2)

bpy.ops.object.select_all(action="DESELECT")
arm.select_set(True)
bpy.context.view_layer.objects.active = arm
bpy.ops.export_scene.gltf(
    filepath=os.path.join(PACK_DIR, "clips_glb", "walk_march_inplace.glb"),
    use_selection=True,
    export_animations=True,
    export_force_sampling=True,
)
# the game (VatBake) bakes animation 0 with body.glb's bone axes: keep only this clip's animation and turn
# its channels back from the axes Blender's FORTUNE import gave Hips, Spine2, Neck, Head and the hands
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shutil
import scabbard_bones
_walk = os.path.join(PACK_DIR, "clips_glb", "walk_march_inplace.glb")
shutil.copyfile(_walk, _walk + ".blender_axes.glb")
scabbard_bones.to_body_frames(_walk + ".blender_axes.glb", BODY_GLB, _walk, keep=bpy.data.actions[-1].name
                              if not arm.animation_data or not arm.animation_data.action else arm.animation_data.action.name)
os.remove(_walk + ".blender_axes.glb")
print("EXPORTED walk_march_inplace.glb & walk_march_inplace.json")
