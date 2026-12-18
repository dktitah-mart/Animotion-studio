"""Hastatus: march -> halt -> combat guard, drawing the gladius on the way (Cascadeur Lite 0.36).

Clip: the march walk (api.walk, shield_carry="side"), the stop transition (api.walk_transition
"stop": two steps, feet together), then the library combat guard (api.combat_idle pose "guard"),
joined with core.stitch at the closest pose; the stop -> guard join is taken at the stop's last
frame with a long blend, so the feet step into the guard and the scutum comes up in 0.7 s.
Over that the right arm draws the gladius the way a Republican legionary did:

  - the scabbard hangs high on the right hip from the belt (the body mesh's own scabbard, skinned
    to Hips): the guard sits on the scabbard mouth just under the belt, the grip at belt level,
    the hilt leaning forward ~12 deg; the left hand carries the scutum, so the sword is on the right;
  - the right hand goes over the hilt from above (pronated: thumb down along the grip, pommel
    leaning forward, the elbow back and out), the scabbard swings forward and a little out on its
    rings, the blade is pulled up and a little forward along it with the elbow rising up and out,
    then the hand turns the point down-forward and up into the guard: the fist at the belt beside
    the scutum's right rim, the elbow at the side, the point at the enemy;
  - from the moment the fist closes the gladius is held in it (api.grab follow="object": the wrist
    turns so the hand holds the blade the way the keys show, the sword rides the fist); the hand
    targets are corrected until the sword held that way stays on the scabbard's line (< 0.5 mm);
  - the hands are turned in the keys ("orient") from how the props sit in the fists, rolled about
    the blade for the least wrist bend off the forearm, and each elbow is aimed down that forearm,
    so the wrists stay within ~45 deg;
  - the scutum is in the left fist on every frame (api.grab follow="object", parented to the hand).
    Its bar is held with the board's top toward the wrist (as on the march), so in the guard the fist
    is low, at the belt, and the board covers the man from the shin to the eyes.

Checks every frame: fist to gladius grip (from the grip frame) and to the scutum bar, the blade
against the body (scabbard and hilt excluded) and the scutum (BVH triangle overlap), the sword's
drift off the scabbard line while it slides out, the wrist bends. Writes clips_json/march_stop_draw.json,
clips_glb/march_stop_draw.glb (skeleton with root motion, props go to sockets: GLADIUS_GRAB /
SCUTUM_GRAB grip_local), previews/march_stop_draw_check.json and, with --render,
previews/hastatus_march_stop_draw.mp4 (EEVEE 1280x720: side, then three-quarter).

blender -b -P build_hastatus_march_draw.py [-- --render] [--frames DIR]
"""
import os
import sys
import json
import math
import shutil
import subprocess
from collections import defaultdict, deque

import bpy
import numpy as np
from mathutils import Vector, Matrix, Euler, Quaternion
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.abspath(os.path.join(HERE, ".."))
REPO = os.environ.get("CASCADEUR_LITE_REPO") or os.path.abspath(os.path.join(PACK, ".."))
sys.path.insert(0, REPO)
from cascadeur_lite import api, mapping, grip, animio
from cascadeur_lite.core import stitch as stc, footlock
sys.path.insert(0, HERE)
import scabbard_bones as sbones

GAME = r"C:\Users\Admin\Documents\RomeVSKarfagen"
_PROPS = os.path.join(PACK, "props")
BODY_GLB = os.path.join(GAME, "models", "studio_src", "mh_roman_1", "body.glb")
GLADIUS_GLB = os.path.join(GAME, "models", "equipments", "prop_01_LOD0.glb")
SCUTUM_GLB = os.path.join(GAME, "models", "equipments", "prop_02_LOD0.glb")
BODY_GLB = BODY_GLB if os.path.exists(BODY_GLB) else os.path.join(_PROPS, "body.glb")
GLADIUS_GLB = GLADIUS_GLB if os.path.exists(GLADIUS_GLB) else os.path.join(_PROPS, "prop_01_LOD0.glb")
SCUTUM_GLB = SCUTUM_GLB if os.path.exists(SCUTUM_GLB) else os.path.join(_PROPS, "prop_02_LOD0.glb")

ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
RENDER = "--render" in ARGS
FRAMES_DIR = ARGS[ARGS.index("--frames") + 1] if "--frames" in ARGS else os.path.join(PACK, "previews", "_frames")
NAME = "march_stop_draw"

MARCH_KIT = [
    {"kg": 6.5, "where": "torso"},
    {"kg": 2.0, "where": "head"},
    {"kg": 6.5, "where": "hand_L"},
    {"kg": 1.8, "where": "belt"},
    {"kg": 1.5, "where": "feet"},
]
WALK_KW = dict(cycle_s=0.98, step_m=0.66, load=MARCH_KIT, overlap=0.45, shield_carry="side",
               live={"pelvis": 1.15, "trunk": 1.35, "arms": 1.15, "head": 1.0})
GUARD_FRAMES = 75        # the guard after the stop
JOIN_BLEND = 20          # frames: stop (feet together) -> guard
TILT_DEG = 30.0          # the scabbard swings forward on its rings while the blade comes out
TILT_OUT_DEG = 12.0      # ... and its top a little out to the right (it hangs leaning in toward the belly)
# the draw, in frames after the stop's last frame (feet together, the halt)
D_REACH, D_GRIP, D_CLEAR, D_GROUP = -6, 5, 19, 35


def smooth(s):
    s = min(1.0, max(0.0, float(s)))
    return s * s * (3.0 - 2.0 * s)


def mj(s):
    s = min(1.0, max(0.0, float(s)))
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


def unit(v):
    v = np.asarray(v, float)
    return v / max(1e-9, np.linalg.norm(v))


# ---------------------------------------------------------------- mesh pieces
def components(me):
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
    out = []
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
        out.append(comp)
    return out


def fix_thigh_under_tunic(me, comps):
    """As the march: the hidden upper thigh tucked under the tunic, the hem flared a little
    (vertex count and order kept)."""
    for comp in comps:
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
    me.update()


def measure_scabbard(me, comps):
    """The sheathed sword on the right hip (pieces skinned to Hips, right of x=-0.14, between
    the knee and the chest). Axis from the chape up to the pommel; the guard is the widest
    slice; the scabbard mouth is the guard's lower face."""
    pieces = []
    for comp in comps:
        co = np.array([me.vertices[v].co[:] for v in comp])
        if co[:, 0].max() < -0.14 and co[:, 2].min() > 0.5 and co[:, 2].max() < 1.25:
            pieces.append(comp)
    allv = sorted({v for c in pieces for v in c})
    co = np.array([me.vertices[v].co[:] for v in allv])
    big = max(pieces, key=len)
    cb = np.array([me.vertices[v].co[:] for v in big])
    ctr = cb.mean(0)
    _, _, vt = np.linalg.svd(cb - ctr, full_matrices=False)
    ax = vt[0] if vt[0][2] > 0 else -vt[0]
    t = (cb - ctr) @ ax
    n = 60
    edges = np.linspace(t.min(), t.max(), n + 1)
    width = np.zeros(n)
    for i in range(n):
        s = cb[(t >= edges[i]) & (t <= edges[i + 1])]
        if len(s):
            r = (s - ctr) - np.outer((s - ctr) @ ax, ax)
            width[i] = max(np.ptp(r @ vt[1]), np.ptp(r @ vt[2]))
    gi = int(np.argmax(width))
    lo = gi
    while lo > 0 and width[lo - 1] > 0.5 * width[gi]:
        lo -= 1
    t_mouth = float(edges[lo])
    gsel = cb[(t >= edges[lo]) & (t <= edges[gi + 1])]
    r = (gsel - ctr) - np.outer((gsel - ctr) @ ax, ax)
    _, _, vg = np.linalg.svd(r, full_matrices=False)
    wide = vg[0] - ax * float(vg[0] @ ax)
    wide = unit(wide)
    if wide[0] > 0:
        wide = -wide
    t_all = (co - ctr) @ ax
    info = {
        "verts": allv,
        "t": dict(zip(allv, t_all)),
        "ctr": ctr, "axis": ax, "wide": wide,
        "t_mouth": t_mouth, "t_tip": float(t_all.min()), "t_top": float(t_all.max()),
        "guard_w": float(width[gi]),
    }
    info["mouth"] = ctr + ax * t_mouth
    info["length"] = t_mouth - info["t_tip"]
    return info


# ---------------------------------------------------------------- props
def import_one(path):
    b0 = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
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
    return ob


def import_scutum(path, target_len=1.10):
    """As the march: origin on the bar behind the boss, front -Y, top +Z, 1.10 m tall."""
    ob = import_one(path)
    zs = [v.co.z for v in ob.data.vertices]
    xs = [v.co.x for v in ob.data.vertices]
    h = max(zs) - min(zs)
    cx = 0.5 * (min(xs) + max(xs))
    gz = min(zs) + 0.50 * h
    scale = target_len / max(h, 1e-4)
    cys = [v.co.y for v in ob.data.vertices if abs(v.co.x - cx) < 0.05 and abs(v.co.z - gz) < 0.025]
    gy = (max(cys) if cys else 0.0) - 0.008
    for v in ob.data.vertices:
        v.co = (v.co - Vector((cx, gy, gz))) * scale
    ob.data.update()
    return ob


def import_gladius(path, blade_len):
    """Origin on the axis at the guard's lower face, +Z toward the pommel, the guard's width
    along X; scaled so the blade is blade_len long (it has to fit the scabbard)."""
    ob = import_one(path)
    co = np.array([v.co[:] for v in ob.data.vertices])
    l = int(np.argmax(np.ptp(co, 0)))
    if l != 2:
        raise RuntimeError("gladius: long axis is not Z")
    z0, z1 = co[:, 2].min(), co[:, 2].max()
    n = 48
    edges = np.linspace(z0, z1, n + 1)
    w = np.zeros(n)
    for i in range(n):
        s = co[(co[:, 2] >= edges[i]) & (co[:, 2] <= edges[i + 1])]
        if len(s):
            w[i] = max(np.ptp(s[:, 0]), np.ptp(s[:, 1]))
    gi = int(np.argmax(w))
    tip_at_bottom = (edges[gi] - z0) > (z1 - edges[gi])
    lo = gi
    if tip_at_bottom:
        while lo > 0 and w[lo - 1] > 0.6 * w[gi]:
            lo -= 1
        zg = edges[lo]
        blade = zg - z0
        sgn = 1.0
    else:
        hi = gi
        while hi < n - 1 and w[hi + 1] > 0.6 * w[gi]:
            hi += 1
        zg = edges[hi + 1]
        blade = z1 - zg
        sgn = -1.0
    cx = 0.5 * (co[:, 0].min() + co[:, 0].max())
    cy = 0.5 * (co[:, 1].min() + co[:, 1].max())
    k = blade_len / blade
    wide_x = np.ptp(co[:, 0]) >= np.ptp(co[:, 1])
    for v in ob.data.vertices:
        p = Vector(((v.co.x - cx) * k, (v.co.y - cy) * k, (v.co.z - zg) * k * sgn))
        if not wide_x:
            p = Vector((p.y, -p.x, p.z))
        v.co = p
    ob.data.update()
    zz = [v.co.z for v in ob.data.vertices]
    print(f"GLADIUS: blade {blade_len:.3f} m, hilt {max(zz):.3f} m, total {max(zz) - min(zz):.3f} m (scale {k:.3f})")
    return ob


# ---------------------------------------------------------------- scene
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.fps = 30
sc.render.fps_base = 1.0

bpy.ops.mesh.primitive_plane_add(size=40.0, location=(0.0, -4.0, -0.0085))
ground = bpy.context.active_object
gmat = bpy.data.materials.new("GroundGrid")
gmat.use_nodes = True
nt = gmat.node_tree
bsdf = nt.nodes["Principled BSDF"]
chk = nt.nodes.new("ShaderNodeTexChecker")
chk.inputs["Scale"].default_value = 80.0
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
body = max([o for o in new_objs if o.type == "MESH"], key=lambda o: len(o.data.vertices))
bpy.context.view_layer.objects.active = arm
if arm.animation_data:
    arm.animation_data.action = None
me = body.data
comps = components(me)
fix_thigh_under_tunic(me, comps)
SCAB = measure_scabbard(me, comps)
m_roles = mapping.get_map(arm, bpy.data.texts)
HIPS = m_roles["hips"]
BELT_Z = None
for comp in comps:          # the belt: the ring of Hips-skinned faces round the waist
    co = np.array([me.vertices[v].co[:] for v in comp])
    if len(comp) > 200 and np.ptp(co[:, 0]) > 0.3 and np.ptp(co[:, 2]) < 0.09 and 0.9 < co[:, 2].mean() < 1.2:
        BELT_Z = (float(co[:, 2].min()), float(co[:, 2].max()))
grip_z = float((SCAB["ctr"] + SCAB["axis"] * (SCAB["t_mouth"] + 0.5 * (SCAB["t_top"] - SCAB["t_mouth"])))[2])
crotch_z = float((arm.matrix_world @ arm.pose.bones[m_roles["thigh_R"]].head).z)
tilt0 = math.degrees(math.atan2(-SCAB["axis"][1], SCAB["axis"][2]))
print(f"SCABBARD: mouth z {SCAB['mouth'][2]:.3f}, grip middle z {grip_z:.3f}, belt z {BELT_Z}, hip joint z {crotch_z:.3f}, "
      f"hilt leaning forward {tilt0:.1f} deg, scabbard {SCAB['length']:.3f} m, guard {SCAB['guard_w']:.3f} m wide")

# hide the sheathed hilt / swing the scabbard: two bones under Hips that the game's VAT bake sees too
# (a shape key never reaches the game: VatBake skins body.glb with the clip's skeleton only).
# "Scabbard" turns about the upper suspension; "SheathedHilt" (under it, at the mouth) shrinks to a
# point inside the mouth on the grip frame. Vertex count and order unchanged.
ax_s = Vector(SCAB["axis"])
mouth = Vector(SCAB["mouth"])
pivot = mouth - ax_s * 0.04            # the upper suspension, just under the mouth
# about +X the top goes forward (-Y); about -Y it goes out to the right (-X)
R_TILT = Matrix.Rotation(math.radians(-TILT_OUT_DEG), 3, "Y") @ Matrix.Rotation(math.radians(TILT_DEG), 3, "X")
TILT_AXIS, TILT_ANGLE = R_TILT.to_quaternion().to_axis_angle()
HILT_VERTS, SCAB_VERTS = [], []
for v in SCAB["verts"]:
    (HILT_VERTS if SCAB["t"][v] > SCAB["t_mouth"] + 0.002 else SCAB_VERTS).append(v)
print(f"SCABBARD split: hilt {len(HILT_VERTS)} verts, scabbard {len(SCAB_VERTS)} verts")
M_AB = arm.matrix_world.inverted() @ body.matrix_world          # body mesh -> armature space
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="EDIT")
_eb = arm.data.edit_bones
if sbones.SCAB_BONE not in _eb:
    _b = _eb.new(sbones.SCAB_BONE)
    _b.head, _b.tail = M_AB @ pivot, M_AB @ (pivot + ax_s * 0.10)
    _b.parent = _eb[HIPS]
    _h = _eb.new(sbones.HILT_BONE)
    _h.head, _h.tail = M_AB @ mouth, M_AB @ (mouth + ax_s * 0.08)
    _h.parent = _b
bpy.ops.object.mode_set(mode="OBJECT")
for _vg in body.vertex_groups:
    if _vg.name not in (sbones.SCAB_BONE, sbones.HILT_BONE):
        _vg.remove(SCAB_VERTS + HILT_VERTS)
for _name, _vs in ((sbones.SCAB_BONE, SCAB_VERTS), (sbones.HILT_BONE, HILT_VERTS)):
    _vg = body.vertex_groups.get(_name) or body.vertex_groups.new(name=_name)
    _vg.add(_vs, 1.0, "REPLACE")
body.vertex_groups[sbones.HILT_BONE].remove(SCAB_VERTS)
body.vertex_groups[sbones.SCAB_BONE].remove(HILT_VERTS)
_B3 = arm.data.bones[sbones.SCAB_BONE].matrix_local.to_3x3()
_M3 = M_AB.to_3x3()


def q_scabbard_local(k):
    """Scabbard bone's pose rotation that turns the scabbard by k of R_TILT about the suspension."""
    Rb = Quaternion(TILT_AXIS, TILT_ANGLE * k).to_matrix()
    return (_B3.inverted() @ _M3 @ Rb @ _M3.inverted() @ _B3).to_quaternion()

blade_len = SCAB["length"] - 0.012
gladius = import_gladius(GLADIUS_GLB, blade_len)
gladius.name = "Gladius"
scutum = import_scutum(SCUTUM_GLB, 1.10)
scutum.name = "Scutum"

# the sword in its scabbard, rest space: guard face on the mouth, axis up the scabbard
z_ax = Vector(SCAB["axis"]).normalized()
x_ax = Vector(SCAB["wide"])
x_ax = (x_ax - z_ax * x_ax.dot(z_ax)).normalized()
y_ax = z_ax.cross(x_ax).normalized()
SHEATH_REST = Matrix.LocRotScale(mouth, Matrix((x_ax, y_ax, z_ax)).transposed().to_quaternion(), None)
CLEAR_D = blade_len + 0.03            # pull this far along the scabbard and the point is out

# ---------------------------------------------------------------- the clip
w = api.walk(arm.name, in_place=False, cycles=2, import_anim=False, variation=0.0, fist=0.0, **WALK_KW)
s = api.walk_transition(arm.name, kind="stop", in_place=False, import_anim=False, **WALK_KW)
g = api.combat_idle(arm.name, frames=(1, GUARD_FRAMES), pose="guard", import_anim=False)
ws = api.stitch([w["doc"], s["doc"]], blend=6, armature=arm.name, import_anim=False)
HALT = int(ws["doc"]["frame_range"][1])
doc, join = stc.stitch(ws["doc"], g["doc"], blend=JOIN_BLEND, exit_frame=HALT, entry_frame=1, step_frames=12)
doc, lock_rep = footlock.lock_feet(doc)
doc["name"] = NAME
F0, F1 = int(doc["frame_range"][0]), int(doc["frame_range"][1])
F_REACH, F_GRIP, F_CLEAR, F_GROUP = HALT + D_REACH, HALT + D_GRIP, HALT + D_CLEAR, HALT + D_GROUP
print(f"CLIP: walk+stop 1..{HALT} (walk {w['doc']['frame_range']}, stop {s['doc']['frame_range']}), guard joined at {HALT}, "
      f"{F0}..{F1}; draw reach {F_REACH}, grip {F_GRIP}, clear {F_CLEAR}, guard {F_GROUP}; join steps {join.get('steps')}")
sc.frame_start, sc.frame_end = F0, F1
KEYS = {int(k["frame"]): k for k in doc["keys"]}
assert sorted(KEYS) == list(range(F0, F1 + 1)), "stitched doc is not keyed on every frame"


def import_doc():
    old = arm.animation_data.action if arm.animation_data else None
    api.import_json(doc, armature=arm.name, frames="keys")
    act = arm.animation_data.action
    for a in list(bpy.data.actions):
        if a is not act and (a.users == 0 or a is old):
            bpy.data.actions.remove(a)
    act.name = NAME


import_doc()

# hips skinning per frame (the scabbard is skinned to Hips only; the arms never move the hips)
pbh = arm.pose.bones[HIPS]
AW, AWi = arm.matrix_world.copy(), arm.matrix_world.inverted()
SKIN, HIPS_Y, HIPS_P = {}, {}, {}
for f in range(F0, F1 + 1):
    sc.frame_set(f)
    SKIN[f] = AW @ pbh.matrix @ pbh.bone.matrix_local.inverted() @ AWi @ body.matrix_world
    HIPS_P[f] = np.array(AW @ pbh.head)
    HIPS_Y[f] = HIPS_P[f][1]


def yaw_of(M):
    v = M.to_3x3() @ Vector((0.0, -1.0, 0.0))
    return math.atan2(v.y, v.x) - math.atan2(-1.0, 0.0)


YAW = {f: yaw_of(SKIN[f]) for f in SKIN}


def Ryaw(f):
    return np.array(Matrix.Rotation(YAW[f], 3, "Z"))


sc.frame_set(F0)
dg = bpy.context.evaluated_depsgraph_get()
ev = body.evaluated_get(dg)
mm = ev.to_mesh()
vm = min(SCAB_VERTS, key=lambda v: abs(SCAB["t"][v] - SCAB["t_mouth"]))
skin_err = ((body.matrix_world @ mm.vertices[vm].co) - (SKIN[F0] @ me.vertices[vm].co)).length
ev.to_mesh_clear()
print(f"SKIN CHECK: hips skinning vs evaluated mesh {skin_err * 1000:.2f} mm")

# ---------------------------------------------------------------- arms in the guard
# The scutum's bar sits across the left fist with the board's top toward the wrist (as it is carried
# on the march), so in the guard the fist holds the bar low, at the belt, the arm reaching down and
# forward, and the board covers the man from the shin to the eyes. The library guard holds the hand
# at shoulder height, which would bend the wrist past 100 deg: the left hand goes down to the belt.
# The right hand comes to the belt beside the scutum's right rim, the elbow at the side, the forearm
# level, so the point goes ahead with the wrist only a little bent. Both relative to the hips, so
# the guard's breathing and weight shifts still move them.
GUARD_L_LOCAL = np.array([0.22, -0.34, 0.17])
GUARD_R_LOCAL = np.array([-0.20, -0.24, 0.15])
GUARD_FOREARM_R = unit([0.05, -0.97, -0.10])      # the right forearm in the guard (body frame)
BASE_HAND_L = {f: np.array(KEYS[f]["p"]["hand_L"], float) for f in KEYS}
for f in range(HALT - 4, F1 + 1):
    k = KEYS[f]
    wj = smooth((f - (HALT - 4)) / float(JOIN_BLEND + 4))
    R = Ryaw(f)
    hl = (1 - wj) * BASE_HAND_L[f] + wj * (HIPS_P[f] + R @ GUARD_L_LOCAL)
    k["p"]["hand_L"] = [round(float(x), 5) for x in hl]
    if "arm_L" in k.get("pole", {}):
        pl = np.array(k["pole"]["arm_L"], float)
        k["pole"]["arm_L"] = [round(float(x), 5) for x in (1 - wj) * pl + wj * (hl + R @ np.array([0.18, 0.12, 0.32]))]
BASE_HAND_R = {}
for f in KEYS:
    h = np.array(KEYS[f]["p"]["hand_R"], float)
    if f >= HALT:
        wr = smooth((f - HALT) / float(F_GROUP - HALT))
        h = (1 - wr) * h + wr * (HIPS_P[f] + Ryaw(f) @ GUARD_R_LOCAL)
    BASE_HAND_R[f] = h
BASE_POLE_R = {f: np.array(KEYS[f]["pole"]["arm_R"], float) for f in KEYS if "arm_R" in KEYS[f].get("pole", {})}
import_doc()


# ---------------------------------------------------------------- scabbard swing and the pull
def tilt_at(f):
    if f < F_GRIP:
        return 0.0
    if f <= F_CLEAR:
        u = (f - F_GRIP) / float(F_CLEAR - F_GRIP)
        return math.sin(0.5 * math.pi * min(1.0, u / 0.55))
    dt = (f - F_CLEAR) / 30.0
    return max(-0.10, math.exp(-5.0 * dt) * math.cos(2.0 * math.pi * 1.5 * dt))


def pull_at(f):
    if f <= F_GRIP:
        return 0.0
    u = min(1.0, (f - F_GRIP) / float(F_CLEAR - F_GRIP))
    return CLEAR_D * (0.35 * smooth(u) + 0.65 * (1.0 - (1.0 - u) ** 1.85))


def sheath_world(f, d=None):
    """World matrix of the sword riding the scabbard on frame f, pulled d along it."""
    d = pull_at(f) if d is None else d
    # the Scabbard bone turns the scabbard rigidly about the suspension; the sword rides it
    Rk = Quaternion(TILT_AXIS, TILT_ANGLE * tilt_at(f)).to_matrix().to_4x4()
    M = Matrix.Translation(pivot) @ Rk @ Matrix.Translation(-pivot) @ Matrix.Translation(ax_s * d) @ SHEATH_REST
    return SKIN[f] @ M


SHEATH = {f: sheath_world(f) for f in range(F0, F_CLEAR + 1)}


# ---------------------------------------------------------------- the sword's turn into the guard
GUARD_BDIR = unit([-0.10, -0.97, 0.20])      # point at the enemy, beside the scutum's right rim, a little up
MID_BDIR = unit([-0.10, -0.72, -0.68])        # the point goes down-forward first, never sideways into the file
GUARD_BACK = unit([-0.90, 0.0, -0.44])        # first pass only: hammer grip, palm in and a little up, thumb on top


def rot_from(blade, wide):
    z = Vector(-np.asarray(blade))
    z.normalize()
    x = Vector(wide)
    x = (x - z * x.dot(z)).normalized()
    y = z.cross(x).normalized()
    return Matrix((x, y, z)).transposed().to_quaternion()


QC = SHEATH[F_CLEAR].to_quaternion()


Q_REL_G = None      # the gladius in the right hand's axes, once it has been taken (api.grab q_prop)
# the right forearm on the hilt: from the elbow, back and out to the right, forward, in and down to the hilt
PULL_FOREARM_R = unit([0.40, -0.70, -0.55])


def least_bend(b_h, y_h, B, FA):
    """The hand turn that puts its blade axis b_h (hand axes) on world B, rolled about the blade so
    its knuckles y_h come as close to the forearm FA as they can (the least wrist bend)."""
    B = Vector(B).normalized()
    H0 = Vector(b_h).rotation_difference(B)
    y1 = H0 @ Vector(y_h)
    p1, p2 = y1 - B * y1.dot(B), FA - B * FA.dot(B)
    a = p1.angle(p2, 0.0)
    if B.dot(p1.cross(p2)) < 0:
        a = -a
    return Quaternion(B, a) @ H0


def q_guard(f):
    b = Ryaw(f) @ GUARD_BDIR
    if Q_REL_G is not None:
        # the hand that points the blade at the enemy with the least bend off the guard's forearm
        b_h = Q_REL_G.to_matrix() @ Vector((0.0, 0.0, -1.0))
        H = least_bend(b_h, Vector((0.0, 1.0, 0.0)), b, Vector(Ryaw(f) @ GUARD_FOREARM_R))
        return H @ Q_REL_G
    wide = unit(np.cross(b, Ryaw(f) @ GUARD_BACK))
    qa, qb = rot_from(b, wide), rot_from(b, -wide)
    return qa if QC.rotation_difference(qa).angle <= QC.rotation_difference(qb).angle else qb


def q_sword(f):
    """The gladius' world rotation as the keys show it."""
    if f <= F_CLEAR:
        return SHEATH[max(F0, f)].to_quaternion()
    qg = q_guard(f)
    sg = mj((f - F_CLEAR) / float(F_GROUP - F_CLEAR))
    qh = QC.slerp(qg, 0.5)
    bh = qh.to_matrix() @ Vector((0, 0, -1))
    qm = bh.rotation_difference(Vector(Ryaw(f) @ MID_BDIR)) @ qh
    if sg < 0.5:
        return QC.slerp(qm, smooth(sg / 0.5))
    return qm.slerp(qg, smooth((sg - 0.5) / 0.5))


def blade_of(q):
    return np.array(q.to_matrix() @ Vector((0, 0, -1)))


def sword_keyed(f):
    if f <= F_CLEAR:
        return SHEATH[max(F0, f)]
    return Matrix.LocRotScale(SHEATH[F_CLEAR].translation, q_sword(f), None)


# ---------------------------------------------------------------- hand orientation from a held prop
def _q_world(bone):
    return (AW @ arm.pose.bones[bone].matrix).to_quaternion()


HAND_ROLE = {s_: m_roles["hand_" + s_] for s_ in "LR"}
HAND_LEAF = {s_: grip.hand_bone(arm, s_) for s_ in "LR"}
sc.frame_set(F0)
LEAF_IN_ROLE = {s_: _q_world(HAND_ROLE[s_]).inverted() @ _q_world(HAND_LEAF[s_]) for s_ in "LR"}
AXES = {s_: animio.grip_axes(arm, arm.pose.bones[HAND_ROLE[s_]], s_) for s_ in "LR"}


def orient_for(side, q_leaf, wgt=1.0):
    """doc "orient" for the hand bone that puts the hand's leaf bone at world rotation q_leaf."""
    Rr = (q_leaf @ LEAF_IN_ROLE[side].inverted()).to_matrix()
    k, _, back, _ = AXES[side]
    return {"fwd": [round(float(x), 5) for x in Rr @ k], "up": [round(float(x), 5) for x in Rr @ back],
            "ref": "fist", "w": round(float(wgt), 3), "wrist_limit": 75.0}


# ---------------------------------------------------------------- the scutum (keys -> Take in hand)
FACE_MARCH = unit([0.96, -0.24, 0.08])
FACE_GUARD = unit([0.30, -0.95, 0.0])
hb_L = HAND_LEAF["L"]


def q_shield(f):
    R = Ryaw(f)
    s_sh = mj((f - (HALT - 4)) / float(JOIN_BLEND + 6))
    face = unit(R @ ((1 - s_sh) * FACE_MARCH + s_sh * FACE_GUARD))
    up = unit(R @ np.array([-0.08 * (1 - s_sh), 0.10 * s_sh, 1.0]))      # in the guard the top leans back a little
    yv = Vector(-face)
    zv = Vector(up)
    zv = (zv - yv * zv.dot(yv)).normalized()
    xv = yv.cross(zv).normalized()
    return Matrix((xv, yv, zv)).transposed().to_quaternion()


def key_scutum():
    if scutum.get(grip.TAG):
        api.release(scutum.name, keep="original")
    scutum.animation_data_clear()
    scutum.parent = None
    scutum.rotation_mode = "QUATERNION"
    for f in range(F0, F1 + 1):
        sc.frame_set(f)
        P, _ = grip.fist(arm, hb_L, "L")
        scutum.location = P
        scutum.rotation_quaternion = q_shield(f)
        scutum.keyframe_insert("location", frame=f)
        scutum.keyframe_insert("rotation_quaternion", frame=f)


def grab_scutum():
    key_scutum()
    sc.frame_set(F0)
    out = api.grab(scutum.name, armature=arm.name, side="L", follow="object", curl=None)
    sc.frame_set(F0)
    corr = q_shield(F0).inverted() @ scutum.matrix_world.to_quaternion()
    return out, corr


held_s, corr_s = grab_scutum()
q_rel_s = Quaternion(held_s["grip_local"]["q_prop"])
for f in range(HALT - 6, F1 + 1):
    q_leaf = q_shield(f) @ corr_s @ q_rel_s.inverted()
    wo = smooth((f - (HALT - 6)) / 14.0)
    KEYS[f].setdefault("orient", {})["hand_L"] = orient_for("L", q_leaf, wo)
    # the elbow on the forearm's line that this hand wants (knuckles straight on from the forearm)
    kn = np.array(q_leaf.to_matrix() @ Vector((0.0, 1.0, 0.0)))
    hl = np.array(KEYS[f]["p"]["hand_L"], float)
    pl = np.array(KEYS[f]["pole"]["arm_L"], float)
    KEYS[f]["pole"]["arm_L"] = [round(float(x), 5) for x in (1 - wo) * pl + wo * (hl - 0.45 * kn + Ryaw(f) @ np.array([0.10, 0.0, 0.0]))]
print(f"SCUTUM provisional: wrist turn max {held_s['wrist_deg_max']} deg, clamped {len(held_s['wrist_clamped'])} frames")
api.release(scutum.name, keep="original")


# ---------------------------------------------------------------- the right arm draws
UPPER_R = arm.data.bones[m_roles["forearm_R"]].parent.name      # the upper arm: its head is the shoulder joint


def shoulder_R(f):
    sc.frame_set(f)
    return np.array(AW @ arm.pose.bones[UPPER_R].head)


SH_R = {}


def set_arm_keys(offsets, q_rel):
    """hand_R / pole arm_R / orient hand_R for the draw. offsets: per-frame hand corrections (the
    sword held in the fist kept on the scabbard's line), eased in over the reach and out after."""
    for f in range(F_REACH, F1 + 1):
        k = KEYS[f]
        base = BASE_HAND_R[f]
        R = Ryaw(f)
        sh = SH_R[f]
        sr = mj((f - F_REACH) / float(F_GRIP - F_REACH))
        if f < F_GRIP:
            tgt = np.array(sword_keyed(f).translation) + offsets.get(F_GRIP, np.zeros(3))
            hand = (1 - sr) * base + sr * tgt + R @ np.array([0.0, -0.04, 0.04]) * math.sin(math.pi * sr)
        elif f <= F_CLEAR:
            hand = np.array(SHEATH[f].translation) + offsets.get(f, np.zeros(3))
        else:
            sg = mj((f - F_CLEAR) / float(F_GROUP - F_CLEAR))
            start = np.array(SHEATH[F_CLEAR].translation) + offsets.get(F_CLEAR, np.zeros(3))
            hand = (1 - sg) * start + sg * base + R @ np.array([-0.015, 0.0, -0.03]) * math.sin(math.pi * sg)
        # the elbow: on the march its own pole; on the hilt drawn back and out behind the hand (the
        # forearm runs along the knuckles of a hand that holds the hilt from above)
        pole0 = BASE_POLE_R.get(f, (sh + hand) * 0.5 + R @ np.array([-0.15, 0.20, 0.0]))
        if q_rel is None:
            pole1 = hand + R @ np.array([-0.12, 0.40, 0.02])
        else:
            kn = np.array((q_sword(max(f, F_GRIP)) @ q_rel.inverted()).to_matrix() @ Vector((0.0, 1.0, 0.0)))
            # on the hilt and the pull the elbow goes up and out to the right, never across the chest
            out = 1.0 if f <= F_CLEAR else 1.0 - mj((f - F_CLEAR) / float(F_GROUP - F_CLEAR))
            pole1 = hand - 0.45 * kn + R @ np.array([-0.10 - 0.30 * out, 0.05 * out, 0.0])
            # from back on the hilt to up in front the elbow travels round the outside, over the top
            u = (f - F_GRIP) / 10.0
            if 0.0 < u < 1.0:
                pole1 = pole1 + R @ np.array([-0.30, 0.0, 0.22]) * math.sin(math.pi * u)
        pole = (1 - sr) * pole0 + sr * pole1
        k["p"]["hand_R"] = [round(float(x), 5) for x in hand]
        k.setdefault("pole", {})["arm_R"] = [round(float(x), 5) for x in pole]
        if q_rel is None:          # first pass: the hammer grip on the blade's line, rolled for the least wrist bend
            wgt = smooth((f - F_REACH) / float(F_GRIP - F_REACH))
            B = Vector(blade_of(q_sword(max(f, F_GRIP))))
            sg = 0.0 if f <= F_CLEAR else mj((f - F_CLEAR) / float(F_GROUP - F_CLEAR))
            FA = Vector(unit(R @ ((1 - sg) * PULL_FOREARM_R + sg * GUARD_FOREARM_R)))
            kk, _, back, bl = AXES["R"]
            Hr = least_bend(bl, kk, B, FA)
            k.setdefault("orient", {})["hand_R"] = {"fwd": [round(float(x), 5) for x in Hr.to_matrix() @ kk],
                                                   "up": [round(float(x), 5) for x in Hr.to_matrix() @ back],
                                                   "ref": "fist", "w": round(wgt, 3), "wrist_limit": 75.0}
        else:                      # the hand that holds the sword the way the keys turn it
            wgt = smooth((f - F_REACH) / float(F_GRIP - F_REACH))
            q_leaf = q_sword(max(f, F_GRIP)) @ q_rel.inverted()
            k.setdefault("orient", {})["hand_R"] = orient_for("R", q_leaf, wgt)


def key_gladius():
    if gladius.get(grip.TAG):
        api.release(gladius.name, keep="original")
    gladius.animation_data_clear()
    gladius.rotation_mode = "QUATERNION"
    for f in range(F0, F1 + 1):
        t, q, _ = sword_keyed(f).decompose()
        gladius.location, gladius.rotation_quaternion = t, q
        gladius.keyframe_insert("location", frame=f)
        gladius.keyframe_insert("rotation_quaternion", frame=f)
        gladius.hide_render = f < F_GRIP
        gladius.hide_viewport = f < F_GRIP
        gladius.keyframe_insert("hide_render", frame=f)
        gladius.keyframe_insert("hide_viewport", frame=f)


offsets, q_rel_g, held_g = {}, None, None
SH_R.update({f: shoulder_R(f) for f in range(F_REACH, F1 + 1)})
for p in range(10):
    set_arm_keys(offsets, q_rel_g)
    import_doc()
    SH_R.update({f: shoulder_R(f) for f in SH_R})
    key_gladius()
    held_g = api.grab(gladius.name, armature=arm.name, side="R", frames=(F_GRIP, F1), frame=F_GRIP,
                      follow="object", curl=None, align=False, wrist_limit=45.0)
    drift = {}
    rot_err = 0.0
    for f in range(F_GRIP, F1 + 1):
        sc.frame_set(f)
        if f <= F_CLEAR:
            drift[f] = np.array(SHEATH[f].translation) - np.array(gladius.matrix_world.translation)
        rot_err = max(rot_err, math.degrees(q_sword(f).rotation_difference(gladius.matrix_world.to_quaternion()).angle))
    worst = max(np.linalg.norm(d) for d in drift.values())
    q_new = Quaternion(held_g["grip_local"]["q_prop"])
    dq = math.degrees(q_rel_g.rotation_difference(q_new).angle) if q_rel_g is not None else 180.0
    print(f"PASS {p}: held sword off the scabbard line {worst * 1000:.2f} mm, off the keyed turn {rot_err:.1f} deg, "
          f"wrist fix max {held_g['wrist_deg_max']} deg ({len(held_g['wrist_clamped'])} clamped), grip turn change {dq:.2f} deg")
    if worst < 0.0005 and dq < 0.5 and not held_g["wrist_clamped"]:
        break
    q_rel_g = q_new
    Q_REL_G = q_new
    for f, d in drift.items():
        offsets[f] = offsets.get(f, np.zeros(3)) + d
print("GLADIUS_GRAB:", held_g)

held_s, _ = grab_scutum()
print("SCUTUM_GRAB:", held_s)

# the scabbard swings on its bone; the sheathed hilt folds into the mouth on the grip frame
HILT_HIDE_SCALE = 1e-4
pb_scab, pb_hilt = arm.pose.bones[sbones.SCAB_BONE], arm.pose.bones[sbones.HILT_BONE]
pb_scab.rotation_mode = "QUATERNION"
for f in range(F0, F1 + 1):
    pb_scab.rotation_quaternion = q_scabbard_local(tilt_at(f))
    pb_scab.keyframe_insert("rotation_quaternion", frame=f)
    pb_hilt.scale = (HILT_HIDE_SCALE,) * 3 if f >= F_GRIP else (1.0, 1.0, 1.0)
    pb_hilt.keyframe_insert("scale", frame=f)
for fc in api._bag(arm).fcurves:
    if fc.data_path == f'pose.bones["{sbones.HILT_BONE}"].scale':
        for kp in fc.keyframe_points:
            kp.interpolation = "CONSTANT"

# fingers: the left fist on the bar; the right hand loose on the march, opens on the reach, closes on the hilt
api.hand_curl(arm.name, 0.92, frames=(F0, F1), sides="L")
api.hand_curl(arm.name, 0.55, frames=(F0, F_REACH), sides="R")
api.hand_curl(arm.name, 0.30, frames=(F_REACH + 3, F_GRIP - 2), sides="R")
api.hand_curl(arm.name, 0.95, frames=(F_GRIP, F1), sides="R")

# ---------------------------------------------------------------- checks
blade_polys = [p for p in gladius.data.polygons if all(gladius.data.vertices[v].co.z < -0.02 for v in p.vertices)]
blade_vidx = sorted({v for p in blade_polys for v in p.vertices})
bmap = {v: i for i, v in enumerate(blade_vidx)}
blade_tris = [[bmap[v] for v in p.vertices] for p in blade_polys]
excl = set(SCAB["verts"])
body_polys = [list(p.vertices) for p in me.polygons if not any(v in excl for v in p.vertices)]
sc_polys = [list(p.vertices) for p in scutum.data.polygons]
hb_R = HAND_LEAF["R"]


def bend(side):
    """Degrees the hand bends off its forearm (knuckles against the forearm's line)."""
    pb = arm.pose.bones[HAND_ROLE[side]]
    fa = (AW.to_3x3() @ (pb.parent.matrix.to_3x3() @ Vector((0, 1, 0)))).normalized()
    kn = (AW.to_3x3() @ (pb.matrix.to_3x3() @ Vector((0, 1, 0)))).normalized()
    return math.degrees(fa.angle(kn))


def joints(side):
    up = arm.data.bones[m_roles["forearm_" + side]].parent.name
    pts = [AW @ arm.pose.bones[n].head for n in (up, m_roles["forearm_" + side], HAND_ROLE[side])]
    return [tuple(round(c, 3) for c in p) for p in pts]


for f in (F_GRIP, (F_GRIP + F_CLEAR) // 2, F_CLEAR, F1):
    sc.frame_set(f)
    print(f"ARMS f{f}: R shoulder/elbow/wrist {joints('R')}  L {joints('L')}  hips {tuple(round(c, 3) for c in AW @ pbh.head)}")

MOUTH_RING = [v for v in SCAB_VERTS if abs(SCAB["t"][v] - SCAB["t_mouth"]) < 0.015]
rows = []
for f in range(F0, F1 + 1):
    sc.frame_set(f)
    dg = bpy.context.evaluated_depsgraph_get()
    row = {"frame": f, "wrist_bend_L": round(bend("L"), 1), "wrist_bend_R": round(bend("R"), 1)}
    P, _ = grip.fist(arm, hb_L, "L")
    G, _ = grip.handle(scutum, P)
    row["scutum_gap_mm"] = round((G - P).length * 1000, 3)
    row["scutum_off_keyed_deg"] = round(math.degrees(q_shield(f).rotation_difference(scutum.matrix_world.to_quaternion()).angle), 1)
    if f >= F_GRIP:
        P, _ = grip.fist(arm, hb_R, "R")
        G, _ = grip.handle(gladius, P)
        row["gladius_gap_mm"] = round((G - P).length * 1000, 3)
        row["sword_off_keyed_deg"] = round(math.degrees(q_sword(f).rotation_difference(gladius.matrix_world.to_quaternion()).angle), 1)
        bd = gladius.matrix_world.to_3x3() @ Vector((0, 0, -1))
        row["blade_dir"] = [round(x, 3) for x in bd.normalized()]
        Mg = gladius.matrix_world
        bt = BVHTree.FromPolygons([Mg @ gladius.data.vertices[v].co for v in blade_vidx], blade_tris)
        ev = body.evaluated_get(dg)
        mm = ev.to_mesh()
        bodyt = BVHTree.FromPolygons([body.matrix_world @ v.co for v in mm.vertices], body_polys)
        # the sword's line against the scabbard as it is drawn (the mouth's middle, evaluated mesh)
        mc = sum((body.matrix_world @ mm.vertices[v].co for v in MOUTH_RING), Vector()) / len(MOUTH_RING)
        dl = mc - Mg.translation
        bdn = bd.normalized()
        row["sword_line_to_mouth_mm"] = round((dl - bdn * dl.dot(bdn)).length * 1000, 3)
        hp = [body.matrix_world @ mm.vertices[v].co for v in HILT_VERTS]
        row["sheathed_hilt_mm"] = round(max((p - hp[0]).length for p in hp) * 1000, 3)
        ev.to_mesh_clear()
        Ms = scutum.matrix_world
        st = BVHTree.FromPolygons([Ms @ v.co for v in scutum.data.vertices], sc_polys)
        row["blade_x_body"] = len(bt.overlap(bodyt))
        row["blade_x_scutum"] = len(bt.overlap(st))
        if f <= F_CLEAR:
            row["off_scabbard_mm"] = round((SHEATH[f].translation - gladius.matrix_world.translation).length * 1000, 3)
    rows.append(row)
held = [r for r in rows if "gladius_gap_mm" in r]
_line = [r["sword_line_to_mouth_mm"] for r in held if r["frame"] <= F_CLEAR]
summary = {
    "frames": [F0, F1], "halt": HALT, "grip": F_GRIP, "clear": F_CLEAR, "guard": F_GROUP,
    "scutum_gap_mm_max": max(r["scutum_gap_mm"] for r in rows),
    "gladius_gap_mm_max": max(r["gladius_gap_mm"] for r in held),
    "off_scabbard_mm_max": max(r.get("off_scabbard_mm", 0) for r in held),
    # how far the sword's line wanders across the scabbard mouth while the blade is in it (the mesh as drawn;
    # the constant part is where the mouth ring's middle sits, not drift)
    "sword_line_drift_mm": round(max(_line) - min(_line), 3),
    "sheathed_hilt_mm_after_grip": max(r["sheathed_hilt_mm"] for r in held),
    "sword_off_keyed_deg_max": max(r["sword_off_keyed_deg"] for r in held),
    "scutum_off_keyed_deg_max": max(r["scutum_off_keyed_deg"] for r in rows),
    "wrist_bend_max": [max(r["wrist_bend_L"] for r in rows), max(r["wrist_bend_R"] for r in rows)],
    "blade_body_frames": [r["frame"] for r in held if r["blade_x_body"]],
    "blade_scutum_frames": [r["frame"] for r in held if r["blade_x_scutum"]],
    "guard_blade_dir": held[-1]["blade_dir"],
    "scabbard": {"mouth_z": round(float(SCAB["mouth"][2]), 3), "grip_mid_z": round(grip_z, 3),
                 "belt_z": [round(z, 3) for z in BELT_Z] if BELT_Z else None, "hip_joint_z": round(crotch_z, 3),
                 "hilt_forward_deg": round(tilt0, 1), "length_m": round(SCAB["length"], 3)},
    "gladius": {"blade_m": round(blade_len, 3)},
    "gladius_grab": held_g, "scutum_grab": held_s,
}
print("CHECK:", json.dumps({k: v for k, v in summary.items() if k not in ("gladius_grab", "scutum_grab")}))
os.makedirs(os.path.join(PACK, "previews"), exist_ok=True)
with open(os.path.join(PACK, "previews", f"{NAME}_check.json"), "w", encoding="utf-8") as fh:
    json.dump({"summary": summary, "frames": rows}, fh, indent=1)

# ---------------------------------------------------------------- clip out
# frames the game needs (time_s as in the GLB, which keys frame f at f / 30 s): the hilt on the hip folds into the scabbard mouth
# on "grip" (bone SheathedHilt scale ~0 from that frame, in the GLB); the sword prop shows from "grip"
doc["events"] = {k_: {"frame": v_, "time_s": round(v_ / 30.0, 4)} for k_, v_ in
                 (("sheathed_hilt_hide", F_GRIP), ("gladius_show", F_GRIP), ("halt", HALT), ("blade_clear", F_CLEAR),
                  ("guard", F_GROUP))}
doc["extra_bones"] = {sbones.SCAB_BONE: {"parent": HIPS, "what": "scabbard, turns about its upper suspension"},
                      sbones.HILT_BONE: {"parent": sbones.SCAB_BONE, "what": "sheathed hilt, scale ~0 from sheathed_hilt_hide"}}
with open(os.path.join(PACK, "clips_json", f"{NAME}.json"), "w", encoding="utf-8") as fh:
    json.dump(doc, fh, indent=1)
bpy.ops.object.select_all(action="DESELECT")
arm.select_set(True)
bpy.context.view_layer.objects.active = arm
bpy.ops.export_scene.gltf(filepath=os.path.join(PACK, "clips_glb", f"{NAME}.glb"), use_selection=True,
                          export_animations=True, export_force_sampling=True)
print(f"EXPORTED {NAME}.glb / .json")

# ---------------------------------------------------------------- the game body with the two bones
# body.glb patched in place of a Blender export (a re-export changes the vertex count, which VAT can't take)
CLIP_GLB = os.path.join(PACK, "clips_glb", f"{NAME}.glb")
GAME_BODY = os.path.join(PACK, "game_body", "body.glb")
os.makedirs(os.path.dirname(GAME_BODY), exist_ok=True)


def _gl(co):          # Blender mesh axes -> glTF mesh axes
    return (co.x, co.z, -co.y)


# the clip's bones in body.glb's axes (Blender's import turned Hips, Spine2, Neck, Head and the hands)
_raw = CLIP_GLB + ".blender_axes.glb"
shutil.copyfile(CLIP_GLB, _raw)
axes_fixed_deg = sbones.to_body_frames(_raw, BODY_GLB, CLIP_GLB, keep=NAME)
print(f"CLIP AXES: bones turned back to body.glb's axes, largest {axes_fixed_deg:.1f} deg")
body_rep = sbones.patch_body(BODY_GLB, CLIP_GLB, GAME_BODY, [_gl(me.vertices[v].co) for v in SCAB_VERTS],
                             [_gl(me.vertices[v].co) for v in HILT_VERTS], hips=HIPS)
print("GAME BODY:", body_rep)
# check: the game's skinning (VatBake) of that body with this clip against Blender's evaluated mesh
from mathutils import kdtree as _kdt
_jb, _bb = sbones.read_glb(GAME_BODY)
_A = _jb["meshes"][_jb["nodes"][sbones._skinned_node(_jb)]["mesh"]]["primitives"][0]["attributes"]
_gpos = sbones.accessor(_jb, _bb, _A["POSITION"]).astype(float)
_j0, _b0 = sbones.read_glb(BODY_GLB)
_A0 = _j0["meshes"][_j0["nodes"][sbones._skinned_node(_j0)]["mesh"]]["primitives"][0]["attributes"]
_same = {k_: bool(np.array_equal(sbones.accessor(_jb, _bb, _A[k_]), sbones.accessor(_j0, _b0, _A0[k_])))
         for k_ in ("POSITION", "NORMAL", "TEXCOORD_0")}
_kd = _kdt.KDTree(len(me.vertices))
for v in me.vertices:
    _kd.insert(_gl(v.co), v.index)
_kd.balance()
_found = [_kd.find(p) for p in _gpos]
_map = np.array([f_[1] for f_ in _found])
# fix_thigh_under_tunic moved the hidden upper thigh in the preview mesh only; those vertices are not compared
_moved = np.array([f_[2] > 1e-5 for f_ in _found])
_hv = sbones.match_vertices(_gpos, [_gl(me.vertices[v].co) for v in HILT_VERTS])
_sv = np.setdiff1d(sbones.match_vertices(_gpos, [_gl(me.vertices[v].co) for v in SCAB_VERTS]), _hv)
_fr = [F0, 40, HALT, F_GRIP - 1, F_GRIP, (F_GRIP + F_CLEAR) // 2, F_CLEAR, F_GROUP, F1]
_ts = [f / 30.0 for f in _fr]          # the GLB keys frame f at f / 30 s
_sk = sbones.skin_check(GAME_BODY, CLIP_GLB, _ts)
_sk_raw = sbones.skin_check(BODY_GLB, _raw, _ts, anim=NAME)
os.remove(_raw)
game_check = {"unchanged_bytes": _same, "vertices": int(len(_gpos)), "frames": {}}
_rest_mask = np.ones(len(_gpos), bool)
_rest_mask[_sv] = _rest_mask[_hv] = False
_rest_mask[_moved] = False
for f, t in zip(_fr, _ts):
    sc.frame_set(f)
    dg = bpy.context.evaluated_depsgraph_get()
    ev = body.evaluated_get(dg)
    mm = ev.to_mesh()
    ref = np.array([_gl(body.matrix_world @ mm.vertices[int(b_)].co) for b_ in _map])
    ev.to_mesh_clear()
    e = np.linalg.norm(_sk[t] - ref, axis=1) * 1000
    e_raw = np.linalg.norm(_sk_raw[t] - ref, axis=1) * 1000
    game_check["frames"][f] = {
        "body_mm": round(float(e[_rest_mask].max()), 3), "scabbard_mm": round(float(e[_sv].max()), 3),
        "hilt_mm": round(float(e[_hv].max()) if f < F_GRIP else 0.0, 3),
        "sheathed_hilt_size_mm": round(float(np.ptp(_sk[t][_hv], 0).max()) * 1000, 3),
        "old_export_body_mm": round(float(e_raw[_rest_mask].max()), 1)}
# where the props sit in the hand sockets of the game (body.glb's hand axes, gltf, metres): grip_local above is
# in Blender's bone axes, which differ from the game's for the hands (the import turned them)
_C = Matrix(((1, 0, 0, 0), (0, 0, 1, 0), (0, -1, 0, 0), (0, 0, 0, 1)))     # Blender world -> gltf


def _grip_game(held, frames):
    ob = bpy.data.objects[held["object"]]
    out = []
    for f in frames:
        sc.frame_set(f)
        Pm = np.array(_C @ ob.matrix_world @ _C.inverted())
        Gh = sbones.node_globals(GAME_BODY, CLIP_GLB, f / 30.0)[held["bone"]]
        Gh[:3, :3] /= np.linalg.norm(Gh[:3, :3], axis=0)[None, :]            # sockets are orthonormalized
        out.append(np.linalg.inv(Gh) @ Pm)
    tr, q, scl = sbones._decompose(out[0])
    drift = max(float(np.abs(m - out[0])[:3].max()) for m in out)
    return {"bone": held["bone"], "p": [round(float(x), 5) for x in tr], "q_xyzw": [round(float(x), 6) for x in q],
            "scale": [round(float(x), 4) for x in scl], "frames": held["frames"], "drift_mm": round(drift * 1000, 3)}


grip_game = {"gladius": _grip_game(held_g, [F_GRIP, F_CLEAR, F_GROUP, F1]),
             "scutum": _grip_game(held_s, [F0, HALT, F_GROUP, F1])}
print("GRIP IN GAME AXES:", json.dumps(grip_game))
doc["grip_game"] = grip_game
with open(os.path.join(PACK, "clips_json", f"{NAME}.json"), "w", encoding="utf-8") as fh:
    json.dump(doc, fh, indent=1)
game_check["axes_fixed_deg"] = round(axes_fixed_deg, 1)
game_check["not_compared_thigh_verts"] = int(_moved.sum())
print("GAME CHECK:", json.dumps(game_check))
summary["game_body"] = body_rep
summary["game_check"] = game_check
summary["grip_game"] = grip_game
with open(os.path.join(PACK, "previews", f"{NAME}_check.json"), "w", encoding="utf-8") as fh:
    json.dump({"summary": summary, "frames": rows}, fh, indent=1)

# ---------------------------------------------------------------- preview
if RENDER or "--stills" in ARGS:
    cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    target = bpy.data.objects.new("CamTarget", None)
    sc.collection.objects.link(target)
    tc = cam.constraints.new("TRACK_TO")
    tc.target = target
    tc.track_axis = "TRACK_NEGATIVE_Z"
    tc.up_axis = "UP_Y"
    sc.render.engine = "BLENDER_EEVEE_NEXT"
    sc.render.resolution_x, sc.render.resolution_y = 1280, 720
    sc.render.resolution_percentage = 100
    sc.eevee.taa_render_samples = 16
    sc.view_settings.view_transform = "AgX"
    sc.render.image_settings.file_format = "PNG"
    hy = HIPS_Y
    cy, y = {}, hy[F0]
    for f in range(F0, F1 + 1):         # the camera follows the hips and settles with them
        y += (hy[f] - y) * 0.35
        cy[f] = y
    passes = [("side", Vector((-3.6, 0.0, 1.2)), 36.0), ("q34", Vector((-2.7, -2.7, 1.4)), 36.0)]
    frames = list(range(F0, F1 + 1))
    if "--stills" in ARGS:
        frames = [int(x) for x in ARGS[ARGS.index("--stills") + 1].split(",")]
    if os.path.isdir(FRAMES_DIR):
        shutil.rmtree(FRAMES_DIR)
    for tag, off, lens in passes:
        cam.data.lens = lens
        d = os.path.join(FRAMES_DIR, tag)
        os.makedirs(d, exist_ok=True)
        for i, f in enumerate(frames):
            sc.frame_set(f)
            target.location = Vector((0.0, cy[f] - 0.1, 0.95))
            cam.location = Vector((off.x, cy[f] + off.y, off.z))
            sc.render.filepath = os.path.join(d, f"f{f:04d}.png" if "--stills" in ARGS else f"{i + 1:04d}.png")
            bpy.ops.render.render(write_still=True)
    import gpu
    print("GPU_RENDERER:", gpu.platform.renderer_get())
    if RENDER and shutil.which("ffmpeg"):
        out = os.path.join(PACK, "previews", f"hastatus_{NAME}.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i", os.path.join(FRAMES_DIR, "side", "%04d.png"),
                        "-framerate", "30", "-i", os.path.join(FRAMES_DIR, "q34", "%04d.png"),
                        "-filter_complex", "[0][1]concat=n=2:v=1[v]", "-map", "[v]", "-c:v", "libx264", "-preset", "slow",
                        "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], check=True)
        shutil.rmtree(FRAMES_DIR)
        print("PREVIEW:", out)
print("DONE", NAME)
