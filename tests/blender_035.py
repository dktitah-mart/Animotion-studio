"""0.35: the lively defence and line moves, every variant (0, 1, 2) and the liveliness
sliders at 2: each still starts on combat_idle's first frame (same live) and comes back to
it, no knee locks straight, no elbow folds shut, a standing foot does not slide."""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import bpy, numpy as np
import cascadeur_lite as cl
from cascadeur_lite import api, mapping
from cascadeur_lite.core import defense
bpy.ops.wm.read_factory_settings(use_empty=True)
try:
    cl.register()
except ValueError:
    pass
sc = bpy.context.scene
sc.render.fps = 30
here = os.path.dirname(os.path.abspath(__file__))
bpy.ops.import_scene.gltf(filepath=os.path.join(here, "..", "test_assets", "models", "mh_roman_3_body.glb"))
a = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
if a.animation_data:
    a.animation_data.action = None
m = mapping.get_map(a, bpy.data.texts)
names = [b.name for b in a.pose.bones if not any(k in b.name for k in ("Index", "Middle", "Ring", "Pinky", "Thumb"))]
W = lambda b: np.array(a.matrix_world @ a.pose.bones[b].head)
u = lambda v: v / np.linalg.norm(v)
ang = lambda p, q, r: math.degrees(math.acos(np.clip(u(q - p) @ u(r - q), -1, 1)))


def snap():
    return {n: (np.array(a.matrix_world @ a.pose.bones[n].head),
                np.array((a.matrix_world @ a.pose.bones[n].matrix).to_quaternion())) for n in names}


def diff(A, B):
    dp = max(float(np.linalg.norm(A[n][0] - B[n][0])) for n in names)
    dq = max(math.degrees(2 * math.acos(min(1.0, abs(float(A[n][1] @ B[n][1]))))) for n in names)
    return dp * 100, dq


IDLE = {}
for lv in (None, 2.0):
    # the guard's own hands drift about their loop mean with "arms" (gait._live_hands), which
    # moves its frame 1 by the clip length; the moves take trunk and pelvis from live
    api.combat_idle(a.name, frames=(1, 60), live=None if lv is None else {"all": lv, "arms": 1.0 / lv})
    sc.frame_set(1)
    IDLE[lv] = snap()
out = {}
for kind, dirs in defense.KINDS.items():
  for dr in dirs:
    for var, lv in ((0, None), (1, None), (2, None), (0, 2.0), (2, 2.0)):
        I = IDLE[lv]
        o = api.combat_move(kind, dr, a.name, in_place=True, variant=var, live=lv)
        d = o["doc"]
        f0, f1 = d["frame_range"]
        sc.frame_set(f0)
        s0 = diff(I, snap())
        sc.frame_set(f1)
        s1 = diff(I, snap())
        kn, el = [], []
        for f in range(f0, f1 + 1):
            sc.frame_set(f)
            kn += [ang(W(m["thigh_" + s]), W(m["shin_" + s]), W(m["foot_" + s])) for s in "LR"]
            el += [ang(W(m["upper_arm_" + s]), W(m["forearm_" + s]), W(m["hand_" + s])) for s in "LR"]
        nm = f"{kind}_{dr}_v{var}" + ("_live2" if lv else "")
        assert s0[0] < 0.05 and s0[1] < 0.5, (nm, s0)          # the join out of the guard
        assert s1[0] < 1.0 and s1[1] < 3.0, (nm, s1)           # and back into it
        assert min(kn) > 15, (nm, min(kn))                     # 0.34 draft: 1 deg, a locked knee
        assert 40 < min(el) and max(el) < 140, (nm, min(el), max(el))   # draft: 162, folded shut
        out[nm] = (round(s1[0], 2), round(s1[1], 1), round(min(kn)), (round(min(el)), round(max(el))))
# world: a standing foot stays where it stands
for kind, dr, var in (("step", "back", 1), ("step", "left", 2), ("turn", "left", 1), ("hit", "front", 2)):
    o = api.combat_move(kind, dr, a.name, in_place=False, variant=var, live=1.5)
    d = o["doc"]
    for s in "LR":
        for c0, c1 in d["contacts"]["foot_" + s]:
            sc.frame_set(c0)
            p0 = W(m["foot_" + s])
            for f in range(c0, c1 + 1):
                sc.frame_set(f)
                assert np.linalg.norm((W(m["foot_" + s]) - p0)[:2]) < 0.005, (kind, dr, s, f)
print("PASS blender_035", len(out), "clips; worst end", max(v[0] for v in out.values()), "cm",
      max(v[1] for v in out.values()), "deg; knee >=", min(v[2] for v in out.values()),
      "; elbows", min(v[3][0] for v in out.values()), "-", max(v[3][1] for v in out.values()))
os._exit(0)
