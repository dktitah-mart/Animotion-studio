"""0.42: clearance, VAT-safe tuck under the tunic and the one-call preview audit, on the
hastatus game body (game_body/body.glb, the spec's mh_roman_1: 23474 vertices) with the real
scutum and gladius.
1. solve_clearance: combat_idle with both props in the fists, plus clips made on purpose (the
   blade pushed into the shield on frames 10-20, the right arm thrown out of the rank's lane on
   frames 25-35). After the solve no clip is left, check_clearance finds none, the feet do not move.
2. tuck_under_cloth: the hidden thigh skin under the tunic skirt is pulled in; the vertex count
   and order, UVs and weights stay the same; in a deep step the thigh no longer pierces the skirt.
3. preview_audit: one call writes audit.json (the keys of the spec) and PNG storyboards from both
   cameras and the speed lanes (no video); the native walk slips < 5 mm and closes its loop.
Run: python tests/blender_042.py (bpy module) or blender -b -P tests/blender_042.py"""
import sys, os, json, math, tempfile
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, ".."))
import bpy
import numpy as np
from mathutils import Vector, Quaternion
from mathutils.bvhtree import BVHTree
from cascadeur_lite import api, mapping, grip, clearance

PACK = os.path.join(here, "..", "hastatus_anim_pack")
OUT = os.environ.get("CL_OUT") or tempfile.mkdtemp(prefix="cl042_")
FAIL = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        FAIL.append(msg)


def imp(rel):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(PACK, rel))
    return [o for o in bpy.data.objects if o not in before]


def body():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = 30
    objs = imp("game_body/body.glb")
    for o in objs:
        if o.name.startswith("Icosphere"):
            bpy.data.objects.remove(o)
    A = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    S = [o for o in bpy.data.objects if o.type == "MESH" and len(o.data.vertices) > 20000][0]
    return A, S


# ------------------------------------------------------------------ 1. clearance
A, S = body()
sh = [o for o in imp("props/prop_02_LOD0.glb") if o.type == "MESH"][0]
wp = [o for o in imp("props/prop_01_LOD0.glb") if o.type == "MESH"][0]
sc = bpy.context.scene
api.combat_idle(A.name, frames=(1, 40), pose="guard")
api.grab(sh.name, armature=A.name, side="L")
api.grab(wp.name, armature=A.name, side="R")
m = mapping.get_map(A, bpy.data.texts)
hb = grip.hand_bone(A, "R")
X = (A.matrix_world.to_3x3() @ Vector((1, 0, 0))).normalized()


def centre(ob):
    return sum((ob.matrix_world @ Vector(c) for c in ob.bound_box), Vector()) / 8.0


for f in range(10, 21):                       # the blade into the shield
    sc.frame_set(f)
    H = grip._hand_world(A, hb).copy()
    to = centre(sh) - H.translation
    to.z = 0.0
    H.translation += to.normalized() * min(0.12, to.length)
    grip.place_hand(A, "R", H, f)
for f in range(25, 36):                       # the right arm out of the lane (his right is -X)
    sc.frame_set(f)
    H = grip._hand_world(A, hb).copy()
    H.translation += -X * 0.2
    grip.place_hand(A, "R", H, f)


def feet():
    out = []
    for f in range(1, 41):
        sc.frame_set(f)
        out.append([A.matrix_world @ A.pose.bones[m[k]].head for k in ("foot_L", "foot_R", "toe_L", "toe_R")])
    return out


before = api.check_clearance(A.name, (1, 40), sh.name, wp.name, lane_width_m=0.75)
kinds = {(c["part"], c["against"]) for c in before}
print("clips before:", len(before), sorted(kinds))
check(any(c["against"] == "shield" and c["part"].startswith("weapon") for c in before), "the blade in the shield is seen")
check(any(c["against"] == "lane" for c in before), "the arm out of the lane is seen")
f0 = feet()
r = api.solve_clearance(A.name, (1, 40), sh.name, wp.name, lane_width_m=0.75)
print({k: v for k, v in r.items() if k not in ("self_clips",)}, r["self_clips"])
check(r["self_clips"] == [], f"no clips left after solve_clearance ({len(r['self_clips'])})")
after = api.check_clearance(A.name, (1, 40), sh.name, wp.name, lane_width_m=0.75)
check(len(after) == 0, f"check_clearance finds none after ({len(after)})")
f1 = feet()
dfoot = max((a - b).length for fa, fb in zip(f0, f1) for a, b in zip(fa, fb)) * 1000
check(dfoot < 0.01, f"the feet do not move ({dfoot:.4f} mm)")
check(r["max_hand_shift_mm"] <= 350.0, f"hand moves stay bounded (the shove was 20 cm) ({r['max_hand_shift_mm']} mm)")

# ------------------------------------------------------------------ 2. tuck under the tunic
A, S = body()
m = mapping.get_map(A, bpy.data.texts)
ps = clearance.mesh_pieces(S)
skirt = [p for p in ps if p["count"] > 1500 and 0.5 < p["z"][0] < 0.58][0]["indices"]
legs = [i for p in ps if p["count"] > 700 and p["z"][0] < 0.05 and 0.7 < p["z"][1] < 0.82 for i in p["indices"]]
sk = set(skirt)


def deep_step():
    W3 = A.matrix_world.to_3x3()
    for s, hip, knee in (("L", -75, 70), ("R", 35, 10)):
        for key, ang in (("thigh_" + s, hip), ("shin_" + s, knee)):
            pb = A.pose.bones[m[key]]
            pb.rotation_mode = "QUATERNION"
            R = W3 @ pb.bone.matrix_local.to_3x3()
            pb.rotation_quaternion = Quaternion((R.inverted() @ Vector((1, 0, 0))).normalized(), math.radians(ang))
    bpy.context.view_layer.update()


def rest():
    for pb in A.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1, 0, 0, 0)
    bpy.context.view_layer.update()


def pierce(sel):
    """Skin points of the thighs that sit outside the skirt (the skirt hit on the way out)."""
    dg = bpy.context.evaluated_depsgraph_get()
    e = S.evaluated_get(dg)
    me = e.to_mesh()
    co = [S.matrix_world @ v.co for v in me.vertices]
    bvh = BVHTree.FromPolygons(co, [tuple(p.vertices) for p in me.polygons if all(v in sk for v in p.vertices)])
    W = A.matrix_world
    out = []
    for s in "LR":
        a, b = W @ A.pose.bones[m["thigh_" + s]].head, W @ A.pose.bones[m["shin_" + s]].head
        ab = b - a
        for i in sel:
            p = co[i]
            t = (p - a).dot(ab) / ab.length_squared
            if t <= 0 or t >= 1:
                continue
            rr = p - (a + ab * t)
            if not 1e-5 < rr.length < 0.2:
                continue
            u = rr.normalized()
            if bvh.ray_cast(p, u, 0.3)[0] is None:
                h = bvh.ray_cast(p, -u, rr.length)
                if h[0] is not None and h[3] > 0.001:
                    out.append(h[3])
    e.to_mesh_clear()
    return len(out), (max(out) * 1000 if out else 0.0)


def snapshot():
    me = S.data
    uv = np.empty(len(me.loops) * 2, dtype=np.float32)
    me.uv_layers[0].data.foreach_get("uv", uv)
    loops = np.empty(len(me.loops), dtype=np.int32)
    me.loops.foreach_get("vertex_index", loops)
    w = [tuple((g.group, round(g.weight, 7)) for g in v.groups) for v in me.vertices]
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    return len(me.vertices), uv, loops, w, co.reshape(-1, 3)


n0, uv0, lp0, w0, co0 = snapshot()
rt = api.tuck_under_cloth(S.name, [{"object": S.name, "indices": skirt}], only=legs, armature=A.name)
print(rt)
n1, uv1, lp1, w1, co1 = snapshot()
moved = [int(i) for i in np.nonzero(np.linalg.norm(co1 - co0, axis=1) > 1e-6)[0]]
check(n0 == n1 == 23474, f"vertex count kept ({n0} -> {n1})")
check(np.array_equal(lp0, lp1), "vertex order / loops kept")
check(np.array_equal(uv0, uv1), "UVs kept")
check(w0 == w1, "bone weights kept")
check(rt["moved"] > 100 and set(moved) <= set(legs), f"only hidden leg skin moved ({len(moved)} verts)")
# pierce before (old positions) and after
S.data.vertices.foreach_set("co", co0.ravel())
S.data.update()
deep_step()
pb_n, pb_mm = pierce(moved)
rest()
S.data.vertices.foreach_set("co", co1.ravel())
S.data.update()
deep_step()
pa_n, pa_mm = pierce(moved)
rest()
print("hidden thigh piercing the skirt in a deep step: before", pb_n, f"{pb_mm:.1f} mm", "after", pa_n, f"{pa_mm:.1f} mm")
check(pb_n >= 20, f"the deep step pierced the skirt before the tuck ({pb_n})")
check(pa_n <= max(2, pb_n // 20) and pa_mm <= 2.0, f"after the tuck almost none ({pa_n}, {pa_mm:.1f} mm)")

# ------------------------------------------------------------------ 3. preview audit
A, S = body()
doc = api.walk(A.name, in_place=True)
doc = doc["doc"] if isinstance(doc, dict) and "doc" in doc else doc
v = doc["walk"]["speed_mps"]
od = os.path.join(OUT, "preview")
res = api.preview_audit(od, A.name, speeds=[0.9, 1.3, 1.6], root_speed=v, tiles=8)
au = json.load(open(os.path.join(od, "audit.json")))
need = ("foot_slip_max_mm", "floor_penetration_max_mm", "loop_pos_delta_mm", "loop_rot_delta_deg",
        "max_knee_lock_deg", "lane_width_max_m", "self_clips", "lanes")
check(all(k in au for k in need), "audit.json has the keys of the spec")
print({k: au[k] for k in need if k != "self_clips"})
pngs = sorted(os.listdir(od))
check(all(f"storyboard_{c}.png" in pngs for c in ("right_34", "front_lane", "speeds")), f"storyboards written {pngs}")
check(not any(p.endswith((".mp4", ".mov")) for p in pngs), "no video")
check(au["foot_slip_max_mm"] < 5.0, f"native walk slips < 5 mm ({au['foot_slip_max_mm']})")
check(au["loop_pos_delta_mm"] < 0.5 and au["loop_rot_delta_deg"] < 0.1, "the cycle closes")
check(len(au["lanes"]) == 3, "three speed lanes")
check(au["lane_width_max_m"] <= 0.78, f"walk fits the 0.78 m lane ({au['lane_width_max_m']})")
check("CL_preview" not in bpy.data.collections, "the scene is left clean")

print("OUT", OUT)
print("ALL PASS" if not FAIL else f"{len(FAIL)} FAIL: {FAIL}")
sys.exit(1 if FAIL else 0)
