"""0.38: armed runs and their transitions on the hastatus body (mh_roman_1, the pack's
body_vat_safe.glb, or argv[-1]). combat_run (3.4-3.8 m/s) and charge (4.4-5.0 m/s) with the
kit: the in-place cycle closes (< 0.05 mm), there is a flight phase, the skinned foot's floor
contact slides < 3 mm and never goes under the floor, the trunk leans 12-15 deg running and
18-22 in the charge, the shield hand stays within 4 cm in the chest frame. Transitions:
walk -> combat_run, combat_run -> stand, stand -> combat_run, combat_run -> charge: their first
and last frames equal the gaits' own first frames (every bone head < 2 mm); a running turn
banks by atan(v^2 / (g R)).
Run: python tests/blender_038.py (bpy module) or blender -b -P tests/blender_038.py."""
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

def heads(f):
    sc.frame_set(f)
    return np.array([np.array(a.matrix_world @ pb.head) for pb in a.pose.bones])

def hand_chest(d):
    """How far each hand moves in the chest's own frame over the cycle (mm)."""
    out = {}
    ch = a.pose.bones[m["chest"]]
    for s in "LR":
        hb = a.pose.bones[m["hand_" + s]]
        P = []
        for f in range(d["frame_range"][0], d["frame_range"][1] + 1):
            sc.frame_set(f)
            P.append(np.array(ch.matrix.inverted() @ hb.head))
        out[s] = round(float(np.linalg.norm(np.ptp(np.array(P), 0))) * 1000, 1)
    return out

def measure(**kw):
    reset()
    o = api.walk(a.name, in_place=False, cycles=2, **kw)
    flight = [f for f in range(o["doc"]["frame_range"][0], o["doc"]["frame_range"][1] + 1)
              if not any(r0 <= f <= r1 for s in "LR" for r0, r1 in o["doc"]["contacts"]["foot_" + s])]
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
            "knee_mid": [round(max(v), 1) for v in K.values()], "speed": o["speed_mps"],
            "flight_frames": len(flight), "lean": o["doc"]["walk"]["trunk_lean_deg"],
            "hand_chest_mm": hand_chest(d2)}



from cascadeur_lite.core import gait

for bad in ({"gait": "combat_run", "speed": 3.0}, {"gait": "charge", "speed": 5.5}):
    try:
        reset(); api.walk(a.name, **bad)
        raise AssertionError(bad)
    except ValueError:
        pass

KIT = {"load": "battle", "weapon_carry": "gladius_low"}
CASES = [
    ("combat_run_side", dict(KIT, gait="combat_run", shield_carry="side"), (12, 15)),
    ("combat_run_front_pilum", dict(KIT, gait="combat_run", shield_carry="front", weapon_carry="pilum_ready"), (12, 15)),
    ("combat_run_spear", dict(KIT, gait="combat_run", speed=3.8, weapon_carry="spear_mid"), (12, 15)),
    ("charge_shield_ram", dict(KIT, gait="charge", arms="shield_ram"), (18, 22)),
    ("charge_weapon_raised", dict(KIT, gait="charge", speed=4.4, arms="weapon_raised"), (18, 22)),
]
out = {}
for name, kw, (l0, l1) in CASES:
    r = measure(**kw)
    out[name] = r
    print(name, r, flush=True)
    lo, hi = gait.RUN_STYLE[kw["gait"]]["range"]
    assert lo - 0.05 <= r["speed"] <= hi + 0.12, (name, r)
    assert r["loop_mm"] < 0.05, (name, r)
    assert r["flight_frames"] >= 2, (name, r)
    assert r["slip_mm"] < 3.0, (name, r)
    assert r["floor_mm"] > -1.0, (name, r)
    assert l0 <= r["lean"] <= l1, (name, r)
    assert r["hand_chest_mm"]["L"] < 40.0, (name, r)

def first(**kw):
    reset(); api.walk(a.name, in_place=True, **kw)
    return heads(1)

def edges(frm, to, **kw):
    reset()
    o = api.locomotion(a.name, frm=frm, to=to, **kw)
    f0, f1 = o["doc"]["frame_range"]
    e0, e1 = heads(f0), heads(f1)
    r = {"frames": f1 - f0 + 1}
    if frm != "stand":
        r["start_mm"] = round(float(np.abs(e0 - first(gait=frm, **kw)).max()) * 1000, 3)
    if to != "stand":
        r["end_mm"] = round(float(np.abs(e1 - first(gait=to, **kw)).max()) * 1000, 3)
    # no pop inside: the largest frame-to-frame jump of a bone head (root motion added back)
    root = o["doc"]["root"]
    J = 0.0
    prev = None
    for i, f in enumerate(range(f0, f1 + 1)):
        x, y, yaw = root[i]
        c, s_ = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        H = heads(f)
        W = np.stack([c * H[:, 0] - s_ * H[:, 1] + x, s_ * H[:, 0] + c * H[:, 1] + y, H[:, 2]], 1)
        if prev is not None:
            J = max(J, float(np.linalg.norm(W - prev, axis=1).max()))
        prev = W
    r["max_step_m"] = round(J, 3)
    return r

TR = {}
for frm, to in (("walk", "combat_run"), ("combat_run", "stand"), ("stand", "combat_run"),
                ("combat_run", "charge"), ("combat_run", "walk")):
    r = edges(frm, to, shield_carry="side", **KIT)
    TR[f"{frm}->{to}"] = r
    print(frm, "->", to, r, flush=True)
    assert r.get("start_mm", 0) < 2.0 and r.get("end_mm", 0) < 2.0, (frm, to, r)
    assert r["max_step_m"] < 0.6, (frm, to, r)

reset()
t = api.walk_transition(a.name, kind="turn", angle=90, gait="combat_run", turn_radius=4.0, **KIT)
tt = t["doc"]["transition"]
want = math.degrees(math.atan(tt["speed_mps"] ** 2 / (9.81 * 4.0)))
assert abs(tt["bank_deg"] - want) < 0.2 and 15 < want < 25, tt
TR["turn_90_run"] = {"bank_deg": tt["bank_deg"], "seconds": tt["seconds"]}
print("turn", TR["turn_90_run"])
print("PASS blender_038", json.dumps({"cycles": out, "transitions": TR}))
os._exit(0)
