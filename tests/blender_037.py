"""0.37: walk styles and shield carry on the hastatus body (mh_roman_1, the pack's
body_vat_safe.glb, or argv[-1]). For all five styles: the skinned foot's contact with the
floor (any foot vertex within 1 mm of the flat-foot sole plane on consecutive frames of a
stance) slides < 2 mm, no foot vertex goes under that plane (< 0.5 mm, float noise), the
in-place cycle closes (every bone's first and last frame < 0.05 mm apart) and the standing
knee at mid-stance bends < 14 deg. Also: the default walk is style "neutral", a shield at
the side picks "soldier_march", the side bend from a held shield is at most 1.2 deg, and the
testudo carry holds the fist above the head.
Run: python tests/blender_037.py (bpy module) or blender -b -P tests/blender_037.py."""
import sys, os, math, json
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, ".."))
import bpy, numpy as np
import cascadeur_lite as cl
from cascadeur_lite import api, mapping
bpy.ops.wm.read_factory_settings(use_empty=True)
try: cl.register()
except ValueError: pass
sc = bpy.context.scene; sc.render.fps = 30
BODY = os.path.join(here, "..", "hastatus_anim_pack", "clips_glb", "body_vat_safe.glb")
if len(sys.argv) > 1 and sys.argv[-1].endswith(".glb"):
    BODY = sys.argv[-1]
bpy.ops.import_scene.gltf(filepath=BODY)
a = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
body = [o for o in bpy.data.objects if o.type == "MESH" and o.find_armature() == a]
body = max(body, key=lambda o: len(o.data.vertices))
m = mapping.get_map(a, bpy.data.texts)

def reset():
    if a.animation_data: a.animation_data.action = None
    for pb in a.pose.bones:
        pb.location=(0,0,0); pb.rotation_quaternion=(1,0,0,0); pb.scale=(1,1,1)

# foot vertices: weighted mostly to foot/toe bones
gi = {g.index: g.name for g in body.vertex_groups}
foot_bones = {s: set() for s in "LR"}
for s in "LR":
    pb = a.pose.bones[m["foot_" + s]]
    foot_bones[s] = {pb.name} | {c.name for c in pb.children_recursive}
fv = {s: [] for s in "LR"}
for v in body.data.vertices:
    w = {}
    for g in v.groups:
        w[gi[g.group]] = g.weight
    for s in "LR":
        if sum(x for n, x in w.items() if n in foot_bones[s]) > 0.5:
            fv[s].append(v.index)
fv = {s: np.array(x) for s, x in fv.items()}

def verts():
    dg = bpy.context.evaluated_depsgraph_get()
    ob = body.evaluated_get(dg); me = ob.to_mesh()
    co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co)
    ob.to_mesh_clear()
    co = co.reshape(-1, 3)
    M = np.array(body.matrix_world)
    return co @ M[:3, :3].T + M[:3, 3]

def knee(s):
    W = a.matrix_world
    th, sh, ft = (a.pose.bones[m[n + "_" + s]] for n in ("thigh", "shin", "foot"))
    u = np.array(W @ th.head - W @ sh.head); v = np.array(W @ ft.head - W @ sh.head)
    return 180.0 - math.degrees(math.acos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))

def measure(**kw):
    reset()
    o = api.walk(a.name, in_place=False, cycles=2, **kw)
    d = o["doc"]; f0, f1 = d["frame_range"]
    P = {}; K = {}
    for f in range(f0, f1 + 1):
        sc.frame_set(f); P[f] = verts()
        lab = d["keys"][f - f0]["label"] if f - f0 < len(d["keys"]) else ""
        for s in "LR":
            if lab == s + " mid-stance": K.setdefault(s, []).append(knee(s))
    # ground plane: the flat-foot sole (median of the lowest foot vertex over the stance)
    lows = [P[f][fv[s], 2].min() for s in "LR" for r0, r1 in d["contacts"]["foot_" + s] for f in range(r0, r1 + 1)]
    plane = float(np.median(lows))
    floor = min(P[f][np.concatenate([fv["L"], fv["R"]]), 2].min() for f in P) - plane
    slip = 0.0
    for s in "LR":
        for r0, r1 in d["contacts"]["foot_" + s]:
            if r1 - r0 < 3: continue
            fr = list(range(r0, r1 + 1))
            Z = np.array([P[f][fv[s], 2] for f in fr]); X = np.array([P[f][fv[s], :2] for f in fr])
            on = Z < plane + 0.001
            for j in np.where(on.any(0))[0]:
                idx = np.where(on[:, j])[0]
                for rr in np.split(idx, np.where(np.diff(idx) != 1)[0] + 1):
                    if len(rr) >= 2:
                        slip = max(slip, float(np.linalg.norm(np.ptp(X[rr, j], 0))))
    reset()
    o2 = api.walk(a.name, in_place=True, **kw)
    d2 = o2["doc"]; g0, g1 = d2["frame_range"]
    def heads(f):
        sc.frame_set(f); return np.array([np.array(a.matrix_world @ pb.head) for pb in a.pose.bones])
    loop = float(np.abs(heads(g0) - heads(g1)).max())
    return {"slip_mm": round(slip * 1000, 2), "floor_mm": round(floor * 1000, 2), "loop_mm": round(loop * 1000, 3),
            "knee_mid": [round(max(v), 1) for v in K.values()], "speed": o["speed_mps"]}


from cascadeur_lite.core import gait, load as _load

# the doc side (no rig): neutral is the default, auto picks the march for a side shield
d0 = gait.make_walk()
assert d0["keys"] == gait.make_walk(style="neutral")["keys"] and d0["walk"]["style"] == "neutral"
ds = gait.make_walk(load="battle", shield_carry="side")
assert ds["walk"]["style"] == "soldier_march", ds["walk"]["style"]
assert abs(ds["load"]["side_bend_deg"]) <= 1.2 + 1e-9, ds["load"]["side_bend_deg"]
assert _load.effects("battle")["side_bend_deg"] > 1.2        # the clamp did something
for bad in ({"style": "drunk"}, {"shield_carry": "back"}, {"midstance_reach": 0.95}):
    try:
        gait.make_walk(**bad)
        raise AssertionError(bad)
    except ValueError:
        pass
dov = gait.make_walk(load="battle", shield_carry="overhead")
for k in dov["keys"]:
    assert k["p"]["hand_L"][2] > k["p"]["head"][2] + 0.05, (k["frame"], k["p"]["hand_L"], k["p"]["head"])
assert dov["walk"]["step_m"] < gait.make_walk(load="battle")["walk"]["step_m"] * 0.85

CASES = [
    ("neutral", {"style": "neutral"}),
    ("soldier_march", {"style": "soldier_march", "load": "battle", "shield_carry": "side"}),
    ("heavy_veteran", {"style": "heavy_veteran", "load": "battle"}),
    ("skirmisher", {"style": "skirmisher"}),
    ("exhausted", {"style": "exhausted", "load": "battle"}),
    ("testudo", {"load": "battle", "shield_carry": "overhead"}),
]
out = {}
for name, kw in CASES:
    r = measure(**kw)
    out[name] = r
    print(name, r, flush=True)
    assert r["slip_mm"] < 2.0, (name, r)
    assert r["floor_mm"] > -0.5, (name, r)
    assert r["loop_mm"] < 0.05, (name, r)
    assert max(r["knee_mid"]) < 14.0, (name, r)
print("PASS blender_037", json.dumps(out))
os._exit(0)
