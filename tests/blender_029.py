"""0.29: return-to-guard clips. Run: blender -b -P tests/blender_029.py (or bpy python)."""
import math, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import bpy
from mathutils import Vector
import cascadeur_lite as cl
from cascadeur_lite import api, mapping

bpy.ops.wm.read_factory_settings(use_empty=True)
try:
    cl.register()
except ValueError:
    pass
sc = bpy.context.scene; sc.render.fps = 30
MODEL = os.environ.get("CL_MODEL", os.path.join(HERE, "test_assets/models/mh_roman_3_body.glb"))
if os.path.exists(MODEL):
    bpy.ops.import_scene.gltf(filepath=MODEL)
    arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
else:
    bpy.ops.object.armature_add(); raise SystemExit("no model")
m = api._map(arm)
W = arm.matrix_world

def act_now():
    a = arm.animation_data.action; a.use_fake_user = True; return a

from mathutils import Matrix

def heads(f, act):
    for pb in arm.pose.bones:   # bones the action does not key are at rest, as in the engine
        pb.matrix_basis = Matrix.Identity(4)
    arm.animation_data.action = act; sc.frame_set(f)
    return {pb.name: (W @ pb.head).copy() for pb in arm.pose.bones}

def knee(s):
    th, sh, ft = (arm.pose.bones[m[r + "_" + s]] for r in ("thigh", "shin", "foot"))
    a = (W @ th.head) - (W @ sh.head); b = (W @ ft.head) - (W @ sh.head)
    return 180.0 - math.degrees(a.angle(b))

api.combat_idle(arm.name, frames=(1, 120)); idle = act_now(); idle.name = "combat_idle"
fails = []
res = {}
for kind in ("thrust", "cut", "shield_bash"):
    api.strike(kind, frame=1, armature=arm.name); st = act_now(); st.name = "strike_" + kind
    for place in ("inplace", "forward"):
        o = api.recover(arm.name, st, idle, place=place, name=f"recover_{kind}_{place}")
        act = bpy.data.actions[o["action"]]; info = o["info"]
        a0, a1 = info["frames"]
        j0 = max((heads(a0, act)[n] - v).length for n, v in heads(int(st.frame_range[1]), st).items())
        hb = heads(1, idle)
        sh = Vector(o["doc"]["recover"]["root_end"]) if place == "forward" else Vector()
        j1 = max((heads(a1, act)[n] - (v + W.to_3x3() @ sh)).length for n, v in hb.items())
        prev = pprev = None; jump = 0.0; acc = 0.0; acc_at = None; kmin = 999; kmax = 0
        for f in range(a0, a1 + 1):
            h = heads(f, act)
            if prev:
                jump = max(jump, max((h[n] - prev[n]).length for n in h))
            if pprev:   # a pop is a jump in speed, not a fast foot
                for n in h:
                    a_ = (h[n] - 2 * prev[n] + pprev[n]).length
                    if a_ > acc:
                        acc, acc_at = a_, (n, f)
            pprev, prev = prev, h
            ks = []
            for s in "LR":
                k = knee(s); kmin = min(kmin, k); kmax = max(kmax, k); ks.append(round(k))
            if os.environ.get("CL_VERBOSE") and (kind, place) == ("cut", "inplace"):
                print("KNEE", f, ks)
        fe = max(info["foot_error_m"].values())
        res[(kind, place)] = dict(frames=a1 - a0 + 1, join0=round(j0, 4), join1=round(j1, 4),
                                  jump=round(jump, 4), acc=round(acc, 4), acc_at=acc_at, knee=(round(kmin, 1), round(kmax, 1)),
                                  foot=fe, steps=len(info["steps"]), root=info["root_end"])
        r = res[(kind, place)]
        if j0 > 0.005 or j1 > 0.005: fails.append((kind, place, "join", j0, j1))
        if jump > 0.09 or acc > 0.025: fails.append((kind, place, "jump", jump, acc))
        if fe > 0.01: fails.append((kind, place, "foot", fe))
        if kmax > 95: fails.append((kind, place, "knee", kmax))
        if (place == "inplace") != (len(info["steps"]) == 2): fails.append((kind, place, "steps"))
for k, v in res.items():
    print("REC", k, v)
print("FAIL" if fails else "PASS", fails)
sys.stdout.flush(); os._exit(1 if fails else 0)
