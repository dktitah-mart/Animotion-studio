"""0.41: paired finishers in one call (api.paired_finisher) on two hastatus bodies.
Three finishers: chest_impale_kickoff, shield_bash_throat_thrust, hamstring_slash_back_thrust.
Each: the point enters within 5 mm of the target bone's aim point (on the blade inside the body)
on the entry frame, the blade does not drift in the victim's body while it is held (< 8 mm),
the attacker ends in his guard (the pose of combat_idle frame 1), the files for Godot are written.
Run: python tests/blender_041.py (bpy module) or blender -b -P tests/blender_041.py"""
import sys, os, json, math, tempfile
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, ".."))
import bpy, bmesh
from mathutils import Vector, Matrix
import cascadeur_lite as cl
from cascadeur_lite import api, mapping, finisher

BODY = os.path.join(here, "..", "hastatus_anim_pack", "clips_glb", "body_vat_safe.glb")
OUT = os.environ.get("CL_OUT") or tempfile.mkdtemp(prefix="cl041_")
FAIL = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        FAIL.append(msg)


def mesh(sc, name, boxes):
    bm = bmesh.new()
    for c, s in boxes:
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation(c) @ Matrix.Diagonal((*s, 1)))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)
    return ob


def load():
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=BODY)
    return [o for o in bpy.data.objects if o not in before and o.type == "ARMATURE"][0]


def rel_heads(arm, frame):
    """Bone heads against the pelvis (the pose itself, wherever the steps took him)."""
    sc = bpy.context.scene
    sc.frame_set(frame)
    m = mapping.get_map(arm, bpy.data.texts)
    H = arm.matrix_world @ arm.pose.bones[m["hips"]].head
    return {pb.name: arm.matrix_world @ pb.head - H for pb in arm.pose.bones}


RUNS0 = [("chest_impale_kickoff", "chest", "kneel_then_ragdoll"),
        ("shield_bash_throat_thrust", "neck", "kneel_then_ragdoll"),
        ("hamstring_slash_back_thrust", "chest", "ragdoll")]
RUNS = [x for x in RUNS0 if x[0] in os.environ.get("CL_ONLY", ",".join(r[0] for r in RUNS0))]
summary = {}
for tname, target, vend in RUNS:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        cl.register()
    except ValueError:
        pass
    sc = bpy.context.scene
    sc.render.fps = 30
    A = load()
    V = load()
    V.location = (0.05, -1.05, 0.0)
    V.rotation_euler = (0.0, 0.0, math.pi)
    bpy.context.view_layer.update()
    glad = mesh(sc, "Gladius", [((0, 0, -0.295), (0.05, 0.008, 0.50)), ((0, 0, -0.045), (0.10, 0.03, 0.02)),
                                ((0, 0, 0.0), (0.03, 0.03, 0.09)), ((0, 0, 0.055), (0.045, 0.04, 0.025))])
    shield = mesh(sc, "Scutum", [((0, 0.04, 0), (0.66, 0.012, 1.10)), ((0, 0, 0), (0.16, 0.016, 0.016))])
    glad.location = (-0.25, 0.0, 0.9)
    shield.location = (0.3, -0.1, 1.0)
    bpy.context.view_layer.update()
    out = os.path.join(OUT, tname)
    r = api.paired_finisher(A.name, V.name, "Gladius", shield="Scutum", template=tname,
                            target_bone=target, hold_frames=16, victim_end=vend, export_dir=out)
    e, h, p = r["entry"], r["hold"], r["pull"]
    print(f"{tname}: fit {[(x['miss_cm'], x['height_miss_cm']) for x in r['fit']['hits']]}, lead {r['lead_m']} m, "
          f"entry {e}, hold {h}, pull {p}")
    check(e["miss_mm"] < 5.0, f"{tname}: point through the {target} on the entry frame ({e['miss_mm']} mm < 5)")
    check(e["depth_m"] > 0.6 * r["penetration_m"],
          f"{tname}: point in the body {e['depth_m']} m (asked {r['penetration_m']})")
    check(h["drift_mm"] < 8.0, f"{tname}: blade held in the wound for 16 frames, drift {h['drift_mm']} mm (< 8)")
    check(p["lateral_mm_max"] < 2.0, f"{tname}: pulled straight back along the blade ({p['lateral_mm_max']} mm)")
    meta = r["sync_meta"]
    end = meta["attacker_end_frame"]
    hc = rel_heads(A, end)
    # his guard: combat_idle frame 1 on the same body
    act = A.animation_data.action
    A.animation_data.action = None
    for pb in A.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    api.combat_idle(A.name, frames=(1, 2))
    hi = rel_heads(A, 1)
    A.animation_data.action = act
    # the body's pose; the fingers hold the shield and the sword (grab's curl), the idle's are open
    body = [n for n in hc if not any(k in n.lower() for k in ("thumb", "index", "middle", "ring", "pinky"))]
    err, wn = max(((hc[n] - hi[n]).length * 1000, n) for n in body)
    check(err < 1.0, f"{tname}: attacker ends in the guard of combat_idle frame 1 (max {err:.3f} mm, {wn})")
    files = r.get("files") or []
    ok = all(os.path.exists(f) and os.path.getsize(f) > 0 for f in files) and len(files) == 3
    if ok:
        with open(files[2]) as fh:
            mj = json.load(fh)
        ok = all(k in mj for k in ("sync_distance_m", "victim_yaw_deg", "events", "hitstop_frames", "duration_s"))
    check(ok, f"{tname}: attacker.glb, victim.glb, sync_meta.json written ({meta['sync_distance_m']} m, "
              f"yaw {meta['victim_yaw_deg']} deg, {meta['duration_s']} s, {len(meta['events'])} events)")
    summary[tname] = {"miss_mm": e["miss_mm"], "depth_m": e["depth_m"], "drift_mm": h["drift_mm"],
                      "guard_mm": round(err, 3), "pull_lat_mm": p["lateral_mm_max"]}
print("SUMMARY", json.dumps(summary))
print("RESULT", "FAIL" if FAIL else "PASS", FAIL)
sys.stdout.flush()
