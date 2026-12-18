"""Hastatus combat set (Cascadeur Lite 0.42): idle, guard, run, slash, thrust, bash, impact, death.

Every clip is built on one guard: the last frame of march_stop_draw (the stance the hastatus ends in
after drawing the gladius: scutum low at the belt, the board from the shin to the eyes, the sword fist
beside the scutum's right rim, the point at the enemy). The props sit in the fists exactly as in
march_stop_draw (its grip_game), so the game's sockets are the same for the whole set.

  idle    a relaxed stance (core/gait make_breath "ease"): weight on one leg, slow breaths, the
          scutum lowered at the left side, the sword hanging point down; loops.
  guard   the guard breathing and alive (make_breath "guard"): weight moving between the feet,
          knees giving, chest/head/hands a moment late; loops.
  run     the armed run (gait combat_run, weapon_carry gladius_low), in place, scutum in front; loops.
  slash / thrust / bash
          the strike templates (core/strikes: chamber, ground-up chain, lunge, contact at peak speed,
          follow-through) laid on top of the breathing guard as additive layers: the strike's own
          motion from its first frame is added to the guard, then the fighter steps back into the
          guard, so the clip loops and keeps breathing; the hands turn as the template turns them.
  impact  combat_move("hit", "front") on top of the guard: the blow gets through, the head and
          trunk snap back, a half step back, back to the guard; plays once.
  death   a heavier hit from the front, the knees go, then rigid-body physics (api.ragdoll_fall)
          drops him on his back; plays once and stays down.

Each clip is checked headless (fists on the grips, foot slip, wrist bends, blade through the body /
the scutum through the legs) and exported as a skeleton GLB in body.glb's bone axes (the two
export fixes of march_stop_draw), with Scabbard / SheathedHilt keyed so the sheathed hilt is hidden
(the sword is in the hand in every combat clip).

    python build_hastatus_combat.py [--clips idle,guard,...] [--render] [--video]
(bpy 5.0 as a module, or blender -b -P ... -- same args)
"""
import os
import sys
import json
import math
import copy
import shutil
import subprocess

import bpy
import numpy as np
from mathutils import Vector, Matrix, Quaternion, Euler

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.abspath(os.path.join(HERE, ".."))
REPO = os.environ.get("CASCADEUR_LITE_REPO") or os.path.abspath(os.path.join(PACK, ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
from cascadeur_lite import api, animio                              # noqa: E402
from cascadeur_lite.core import animjson as aj, strikes, defense    # noqa: E402
import scabbard_bones as sbones                                     # noqa: E402

ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
ALL = ["idle", "guard", "run", "slash", "thrust", "bash", "impact", "death"]
CLIPS = ARGS[ARGS.index("--clips") + 1].split(",") if "--clips" in ARGS else ALL
RENDER = "--render" in ARGS
VIDEO = "--video" in ARGS
OUT_PREV = os.environ.get("HASTATUS_PREVIEWS") or os.path.join(PACK, "previews")
FPS = 30

BODY_GLB = os.path.join(PACK, "game_body", "body.glb")
GLADIUS_GLB = os.path.join(PACK, "props", "prop_01_LOD0.glb")
SCUTUM_GLB = os.path.join(PACK, "props", "prop_02_LOD0.glb")
DRAW_JSON = os.path.join(PACK, "clips_json", "march_stop_draw.json")
BLADE_LEN = 0.435                   # fitted to the scabbard in march_stop_draw
BATTLE_KIT = [{"kg": 6.5, "where": "torso"}, {"kg": 2.0, "where": "head"}, {"kg": 6.5, "where": "hand_L"},
              {"kg": 1.2, "where": "hand_R"}, {"kg": 1.8, "where": "belt"}, {"kg": 1.5, "where": "feet"}]
LIVE = {"pelvis": 1.2, "trunk": 1.3, "arms": 1.2, "head": 1.1}


def smooth(s):
    s = min(1.0, max(0.0, float(s)))
    return s * s * (3.0 - 2.0 * s)


def unit(v):
    v = np.asarray(v, float)
    return v / max(1e-9, np.linalg.norm(v))


def rz(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# ---------------------------------------------------------------- props (as march_stop_draw)
def import_one(path):
    b0 = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    objs = [o for o in bpy.data.objects if o not in b0]
    meshes = [o for o in objs if o.type == "MESH"]
    if len(meshes) > 1:
        bpy.ops.object.select_all(action="DESELECT")
        for mm in meshes:
            mm.select_set(True)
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
    ob = import_one(path)
    co = np.array([v.co[:] for v in ob.data.vertices])
    if int(np.argmax(np.ptp(co, 0))) != 2:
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
    if (edges[gi] - z0) > (z1 - edges[gi]):
        lo = gi
        while lo > 0 and w[lo - 1] > 0.6 * w[gi]:
            lo -= 1
        zg, blade, sgn = edges[lo], edges[lo] - z0, 1.0
    else:
        hi = gi
        while hi < n - 1 and w[hi + 1] > 0.6 * w[gi]:
            hi += 1
        zg, blade, sgn = edges[hi + 1], z1 - edges[hi + 1], -1.0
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
    return ob


# ---------------------------------------------------------------- scene
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.fps = FPS
sc.render.fps_base = 1.0
before = set(bpy.data.objects)
bpy.ops.import_scene.gltf(filepath=BODY_GLB, bone_heuristic="FORTUNE")
new_objs = [o for o in bpy.data.objects if o not in before]
arm = [o for o in new_objs if o.type == "ARMATURE"][0]
body = max([o for o in new_objs if o.type == "MESH"], key=lambda o: len(o.data.vertices))
if arm.animation_data:
    arm.animation_data.action = None
for a in list(bpy.data.actions):
    bpy.data.actions.remove(a)
bpy.context.view_layer.objects.active = arm
M = api._map(arm)
K0, SO, AL = api._arm_fit(arm, M)
LEG = animio.leg_length(arm, M)
gladius = import_gladius(GLADIUS_GLB, BLADE_LEN)
gladius.name = "Gladius"
scutum = import_scutum(SCUTUM_GLB, 1.10)
scutum.name = "Scutum"
print(f"RIG: leg {LEG:.3f} m, k0 {K0:.4f}, arm {AL * K0:.3f} m, verts {len(body.data.vertices)}")

# glTF axes and the game's hand frames (VatBake: body.glb rest x the clip's channels in body axes)
C4 = Matrix(((1, 0, 0, 0), (0, 0, 1, 0), (0, -1, 0, 0), (0, 0, 0, 1)))
_bj, _ = sbones.read_glb(BODY_GLB)
_bnames, _bpar = sbones._names(_bj), sbones._parents(_bj)


def game_rest(name):
    return Matrix(sbones._rest_glob(_bj, _bnames[name], _bpar).tolist())


E_FIX = {}
for _nm in ("LeftHand", "RightHand"):
    _B = arm.matrix_world @ arm.data.bones[_nm].matrix_local
    E_FIX[_nm] = _B.inverted() @ C4.inverted() @ game_rest(_nm)


def hand_game(name):
    """The hand node's global in the game (gltf axes) on the current frame, orthonormal."""
    pb = arm.pose.bones[name]
    G = C4 @ (arm.matrix_world @ pb.matrix) @ E_FIX[name]
    t, q, _s = G.decompose()
    return Matrix.LocRotScale(t, q, None)


DRAW = json.load(open(DRAW_JSON, encoding="utf-8"))
GRIP_GAME = DRAW["grip_game"]


def seat_props():
    """Parent the props to the hand bones where march_stop_draw's grip_game puts them."""
    for ob, key in ((gladius, "gladius"), (scutum, "scutum")):
        g = GRIP_GAME[key]
        x, y, z, w = g["q_xyzw"]
        Gl = Matrix.LocRotScale(Vector(g["p"]), Quaternion((w, x, y, z)), None)
        world = C4.inverted() @ hand_game(g["bone"]) @ Gl @ C4
        ob.parent = None
        ob.parent = arm
        ob.parent_type = "BONE"
        ob.parent_bone = g["bone"]
        bpy.context.view_layer.update()
        ob.matrix_world = world
        bpy.context.view_layer.update()


# ---------------------------------------------------------------- the guard every clip shares
GK = DRAW["keys"][-1]
_h0 = np.array(GK["p"]["hips"], float)
_o0 = np.array([_h0[0], _h0[1], 0.0])
GUARD_RIG = {"p": {n: (np.array(v, float) - _o0).tolist() for n, v in GK["p"].items()},
             "pole": {n: (np.array(v, float) - _o0).tolist() for n, v in GK["pole"].items()}}
GUARD_T = {"p": {n: (np.array(v) / K0).tolist() for n, v in GUARD_RIG["p"].items()},
           "pole": {n: (np.array(v) / K0).tolist() for n, v in GUARD_RIG["pole"].items()}}
G_OR = {n: GK["orient"][n] for n in ("hand_L", "hand_R", "head")}
# the scutum 9 cm further out than at the end of march_stop_draw: its lower board clears the front knee
for _t, _k in ((GUARD_RIG, 1.0), (GUARD_T, 1.0 / K0)):
    _t["p"]["hand_L"] = (np.array(_t["p"]["hand_L"]) + np.array([0.0, -0.09, 0.0]) * _k).tolist()
    _t["pole"]["arm_L"] = (np.array(_t["pole"]["arm_L"]) + np.array([0.0, -0.09, 0.0]) * _k).tolist()
LIB = aj.load(api.BUNDLED_POSES)
LIB["poses"]["guard_h"] = GUARD_T
LIB_PATH = os.path.join("/tmp", "poses_hastatus.json")
with open(LIB_PATH, "w", encoding="utf-8") as fh:
    json.dump(LIB, fh)


# ---------------------------------------------------------------- rotations and orient helpers
def frame3(fwd, up):
    f = unit(fwd)
    u = unit(np.asarray(up, float) - f * float(np.dot(up, f)))
    return np.column_stack([f, u, np.cross(f, u)])


def rot_between(a, b):
    """Smallest rotation taking direction a to direction b."""
    a, b = unit(a), unit(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else -np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def rot_slerp(R, w):
    """Identity -> R, a fraction w of the way."""
    q = Matrix(R.tolist()).to_quaternion()
    return np.array(Quaternion().slerp(q, float(w)).to_matrix())


def orient_rot(o, R):
    out = {"fwd": [round(float(x), 4) for x in unit(R @ np.array(o["fwd"]))],
           "up": [round(float(x), 4) for x in unit(R @ np.array(o["up"]))]}
    for k in ("ref", "wrist_limit"):
        if k in o:
            out[k] = o[k]
    return out


def trunk_rot(p, p0):
    """How the hips -> chest line turned from p0 to p (a lean, for the hands to follow)."""
    return rot_between(np.array(p0["chest"]) - np.array(p0["hips"]), np.array(p["chest"]) - np.array(p["hips"]))


def r3(v):
    return [round(float(x), 5) for x in v]


def contacts_from(keys, names=("foot_L", "foot_R"), z_tol=0.012, v_tol=0.004):
    """Contact runs from the foot tracks: on the floor height and not moving."""
    out = {}
    for n in names:
        z0 = min(k["p"][n][2] for k in keys)
        on = []
        for i, k in enumerate(keys):
            p = np.array(k["p"][n])
            q = np.array(keys[max(0, i - 1)]["p"][n])
            r = np.array(keys[min(len(keys) - 1, i + 1)]["p"][n])
            v = max(np.linalg.norm(p - q), np.linalg.norm(r - p))
            on.append(p[2] - z0 < z_tol and v < v_tol)
        runs, a = [], None
        for i, o in enumerate(on + [False]):
            if o and a is None:
                a = i
            if not o and a is not None:
                if i - a >= 3:
                    runs.append([keys[a]["frame"], keys[i - 1]["frame"]])
                a = None
        out[n] = runs
    return out


# ---------------------------------------------------------------- the guard (breathing, alive)
def base_guard(seconds=4.0, seed_shift=0):
    d = api.breathing_stance(arm.name, style="guard", seconds=seconds, pose="guard_h", library=LIB_PATH,
                             import_anim=False, load=BATTLE_KIT, live=LIVE, spring=1.0)["doc"]
    k0 = d["keys"][0]
    for k in d["keys"]:
        R = rot_slerp(trunk_rot(k["p"], k0["p"]), 0.8)
        k.setdefault("orient", {})
        for n in ("hand_L", "hand_R"):
            k["orient"][n] = orient_rot(G_OR[n], R)
    return d


def dense_doc(doc):
    """Every frame of a doc as {frame: {"p", "pole", "q", "orient"}}."""
    a, b = doc["frame_range"]
    ev = aj.evaluate(doc)
    out = {}
    for i, f in enumerate(range(a, b + 1)):
        k = {"p": {n: v[i].copy() for n, v in ev["p"].items()},
             "pole": {n: v[i].copy() for n, v in ev["pole"].items()},
             "q": {n: v[i].copy() for n, v in ev["q"].items()},
             "orient": {}}
        if any(kk.get("orient") for kk in doc["keys"]):
            k["orient"] = aj.orient_at(doc, f) or {}
        out[f] = k
    return out


def base_frames(G, n):
    """n frames of the guard G, its own drift spread so frame n == frame 1 (the clip loops)."""
    D = dense_doc(G)
    a, b = G["frame_range"]
    span = b - a + 1
    out = []
    for i in range(n):
        out.append(copy.deepcopy(D[a + (i % (span - 1))]))
    last = D[a + ((n - 1) % (span - 1))]
    first = D[a]
    for i, k in enumerate(out):
        s = i / max(1, n - 1)
        for fld in ("p", "pole"):
            for nm in k[fld]:
                k[fld][nm] = k[fld][nm] - s * (last[fld][nm] - first[fld][nm])
    return out


_bh = arm.data.bones[M["hips"]].head_local
HIP_JOINT = {s_: np.array(arm.data.bones[M["thigh_" + s_]].head_local - _bh) for s_ in "LR"}
REACH = 0.955 * LEG
UPPER = ("hips", "chest", "shoulder_L", "shoulder_R", "head", "hand_L", "hand_R")


def keep_reach(keys):
    """Lower the body where a planted leg would have to be longer than it is (a lunge from the
    hastatus' wide guard): the hips sink instead of the rear foot sliding. Smoothed, so no pop."""
    drop = []
    for k in keys:
        h = np.array(k["p"]["hips"])
        dz = 0.0
        for s_ in "LR":
            ft = np.array(k["p"]["foot_" + s_])
            hj = h + HIP_JOINT[s_]
            hor = np.linalg.norm((hj - ft)[:2])
            if hor >= REACH:
                continue
            v = math.sqrt(REACH * REACH - hor * hor)
            dz = max(dz, (hj[2] - ft[2]) - v)
        drop.append(dz)
    drop = np.array(drop)
    n = len(drop)
    if drop.max() <= 0:
        return 0.0
    hw = 4                                   # hold the peak a little, then ease (no pop)
    held = np.array([drop[max(0, i - hw):i + hw + 1].max() for i in range(n)])
    ker = np.exp(-0.5 * (np.arange(-6, 7) / 3.0) ** 2)
    ker /= ker.sum()
    pad = np.concatenate([np.full(6, held[0]), held, np.full(6, held[-1])])
    sm = np.convolve(pad, ker, mode="same")[6:-6]
    sm = np.maximum(sm, drop)
    for k, dz in zip(keys, sm):
        for nm in UPPER:
            if nm in k["p"]:
                k["p"][nm][2] = round(k["p"][nm][2] - float(dz), 5)
        for nm in ("arm_L", "arm_R"):
            if nm in k.get("pole", {}):
                k["pole"][nm][2] = round(k["pole"][nm][2] - float(dz), 5)
    return float(sm.max())


PARENT_OF = {"shoulder_L": "chest", "shoulder_R": "chest", "head": "chest"}


def layer(G, over, n_tail, ret0, ret_len, step=("foot_L", 6, 18, 0.05), keep_hands_rel=(), name="clip",
          travel=1.0, step_scale=1.0):
    """The guard G plus over's motion from its first frame (additive). From frame ret0 the
    added motion fades out over ret_len frames (smooth), the foot in `step` steps back to the
    guard on a lift (frames ret0+a .. ret0+b, lift metres); n_tail frames after the last of
    `over`. The result loops back to the guard's first frame."""
    O = dense_doc(over)
    oa, ob = over["frame_range"]
    n = max(ob - oa + 1, ret0 + ret_len) + n_tail
    B = base_frames(G, n)
    o0 = O[oa]
    rot0 = {n_: frame3(o["fwd"], o.get("up", [0, 0, 1])) for n_, o in (o0["orient"] or {}).items()}
    q0 = {n_: Quaternion(v) for n_, v in o0["q"].items()}
    keys = []
    for i in range(n):
        f = i + 1
        of = O[min(oa + i, ob)]
        w = smooth((f - ret0) / float(ret_len))                    # 0 -> 1 back to the guard
        k = B[i]
        p = {}
        dh = of["p"]["hips"] - o0["p"]["hips"]
        cut = np.array([dh[0], dh[1], 0.0]) * (1.0 - travel)     # less of the template's body travel
        for nm, v in k["p"].items():
            src = nm if nm in of["p"] else PARENT_OF.get(nm)
            d = (of["p"][src] - o0["p"][src]) if src in of["p"] else np.zeros(3)
            if nm.startswith("foot_"):
                d = np.array([d[0] * step_scale, d[1] * step_scale, d[2]])
            else:
                d = d - cut
            if step and nm == step[0]:
                s = smooth((f - ret0 - step[1]) / float(step[2] - step[1]))
                lift = step[3] * math.sin(math.pi * min(1.0, max(0.0, (f - ret0 - step[1]) / float(step[2] - step[1]))))
                d = d * (1.0 - s) + np.array([0, 0, lift])
            else:
                d = d * (1.0 - w)
            p[nm] = v + d
        for nm in keep_hands_rel:            # a hand that keeps its place on the chest (the shield)
            p[nm] = k["p"][nm] + (p["chest"] - k["p"]["chest"])
        pole = {}
        for nm, v in k["pole"].items():
            d = (of["pole"][nm] - o0["pole"][nm]) if nm in of["pole"] else (p["chest"] - k["p"]["chest"])
            if nm.startswith("arm"):
                d = d - cut
            pole[nm] = v + d * (1.0 - w)
        orient = {}
        Rt = rot_slerp(trunk_rot(p, k["p"]), 0.7)
        for nm, o in (k["orient"] or {}).items():
            if nm in rot0 and nm in (of["orient"] or {}):
                Rd = frame3(of["orient"][nm]["fwd"], of["orient"][nm].get("up", [0, 0, 1])) @ rot0[nm].T
                R = rot_slerp(Rd, 1.0 - w)
            else:
                R = Rt
            orient[nm] = orient_rot(o, R)
        key = {"frame": f, "interp": "smooth", "p": {nm: r3(v) for nm, v in p.items()},
               "pole": {nm: r3(v) for nm, v in pole.items()}, "orient": orient}
        if "hips" in of["q"]:
            dq = Quaternion(of["q"]["hips"]) @ q0["hips"].inverted()
            dq = Quaternion().slerp(dq, 1.0 - w)
            key["q"] = {"hips": [round(float(x), 6) for x in dq]}
        keys.append(key)
    keep_reach(keys)
    doc = {"format": G.get("format"), "version": G.get("version"), "units": "m", "up": "Z", "forward": "-Y",
           "fps": FPS, "frame_range": [1, n], "keys": keys, "name": name, "loop": True}
    if any("q" in k for k in keys):
        doc["q_space"] = "rest"
        for k in keys:
            k.setdefault("q", {"hips": [1.0, 0.0, 0.0, 0.0]})
    doc["contacts"] = contacts_from(keys)
    return doc


# ---------------------------------------------------------------- one clip onto the rig
def clear_anim():
    if arm.animation_data:
        arm.animation_data.action = None
    for a in list(bpy.data.actions):
        bpy.data.actions.remove(a)
    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()


def put_on_rig(name, doc, curl=0.92):
    clear_anim()
    a, b = doc["frame_range"]
    sc.frame_start, sc.frame_end = a, b
    api.import_json(doc, armature=arm.name, frames="keys")
    act = arm.animation_data.action
    act.name = name
    api.hand_curl(arm.name, curl, frames=(a, b), sides="LR")
    # the sword is in the hand: the sheathed hilt is folded away, the scabbard at rest
    for bn, s in ((sbones.SCAB_BONE, 1.0), (sbones.HILT_BONE, 1e-4)):
        pb = arm.pose.bones[bn]
        pb.rotation_mode = "QUATERNION"
        pb.location = (0, 0, 0)
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.scale = (s, s, s)
        for f in (a, b):
            for path in ("location", "rotation_quaternion", "scale"):
                pb.keyframe_insert(path, frame=f)
    sc.frame_set(a)
    bpy.context.view_layer.update()
    seat_props()
    return act


# ---------------------------------------------------------------- checks
from mathutils.bvhtree import BVHTree   # noqa: E402


def _bone_w(role):
    return arm.matrix_world @ arm.pose.bones[M[role]].head


def blade_points():
    """Gladius blade samples (world), from the guard to the tip, every 2 cm."""
    co = [gladius.matrix_world @ v.co for v in gladius.data.vertices]
    z = [v.co.z for v in gladius.data.vertices]
    tip_i = int(np.argmin(z))
    tip = co[tip_i]
    root = gladius.matrix_world @ Vector((0, 0, 0))
    n = 22
    return [root.lerp(tip, i / n) for i in range(2, n + 1)], (tip - root).normalized()


SCUTUM_PTS = None


def scutum_points():
    global SCUTUM_PTS
    if SCUTUM_PTS is None:
        vs = scutum.data.vertices
        SCUTUM_PTS = [v.index for v in vs][::max(1, len(vs) // 400)]
    mw = scutum.matrix_world
    return [mw @ scutum.data.vertices[i].co for i in SCUTUM_PTS]


_VG = None


def _dominant_bones():
    global _VG
    if _VG is None:
        names = {g.index: g.name for g in body.vertex_groups}
        _VG = []
        for v in body.data.vertices:
            gs = sorted(v.groups, key=lambda g: -g.weight)
            _VG.append(names.get(gs[0].group, "") if gs else "")
    return _VG


def inside(bvh, p, skip=(), touch=0.006):
    """A prop point touching or through the skin: 1 when it is within `touch` of the body surface,
    not counting the parts in `skip` (bone-name prefixes: the arm that holds the prop).
    (The body's normals can't be trusted for an inside test: the tunic and armour are open shells.)"""
    loc, nrm, idx, dist = bvh.find_nearest(p, touch)
    if loc is None:
        return 0.0
    vg = _dominant_bones()
    b = vg[body.data.polygons[idx].vertices[0]]
    return 0.0 if any(b.startswith(s_) for s_ in skip) else 1.0


ARM_L = ("LeftArm", "LeftForeArm", "LeftHand", "LeftShoulder", "mixamorig:LeftHand")
ARM_R = ("RightArm", "RightForeArm", "RightHand", "RightShoulder", "mixamorig:RightHand")
SHIELD_SKIP = ARM_L + ("mixamorig:RightHand", "RightHand")     # the sword fist rests on the scutum's rim in the guard


def wrist_bend(side):
    fa = arm.pose.bones[M["forearm_" + side]]
    hd = arm.pose.bones[M["hand_" + side]]
    a = (arm.matrix_world.to_3x3() @ (fa.tail - fa.head)).normalized()
    b = (arm.matrix_world.to_3x3() @ (hd.tail - hd.head)).normalized()
    return math.degrees(a.angle(b))


def audit(name, doc):
    a, b = doc["frame_range"]
    rows = []
    feet = {s: [] for s in ("L", "R")}
    for f in range(a, b + 1):
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        bvh = BVHTree.FromObject(body, dg)
        hR, hL = _bone_w("hand_R"), _bone_w("hand_L")
        pts, bdir = blade_points()
        blade_in = sum(inside(bvh, p, ARM_R) for p in pts if (p - hR).length > 0.13)
        sc_in = sum(inside(bvh, p, SHIELD_SKIP) for p in scutum_points())
        for s in feet:
            feet[s].append(_bone_w("foot_" + s).copy())
        rows.append({"frame": f, "blade_touch_pts": int(blade_in), "scutum_touch_pts": int(sc_in),
                     "wrist_L": round(wrist_bend("L"), 1), "wrist_R": round(wrist_bend("R"), 1),
                     "blade_dir": [round(x, 3) for x in bdir],
                     "tip_z": round(min(p.z for p in pts), 3)})
    slip = {}
    vy = float((doc.get("walk") or {}).get("speed_mps") or 0.0)      # an in-place cycle: the ground moves back
    for s, side in (("L", "foot_L"), ("R", "foot_R")):
        mx = 0.0
        for r0, r1 in (doc.get("contacts") or {}).get(side, []):
            ps = [p + Vector((0, -vy * (i / FPS), 0)) for i, p in enumerate(feet[s][r0 - a:r1 - a + 1])]
            if len(ps) > 1:
                mx = max(mx, max((p - ps[0]).xy.length for p in ps))
        slip[side] = round(mx * 1000, 1)
    floor = round(min(min(p.z for p in feet["L"]), min(p.z for p in feet["R"])) * 1000, 1)
    loop = None
    if doc.get("loop"):
        sc.frame_set(a)
        m0 = {pb.name: (arm.matrix_world @ pb.matrix).copy() for pb in arm.pose.bones}
        sc.frame_set(b)
        loop = round(max((((arm.matrix_world @ pb.matrix).translation - m0[pb.name].translation).length)
                         for pb in arm.pose.bones) * 1000, 2)
    summ = {"clip": name, "frames": [a, b],
            "blade_touch_frames": [r["frame"] for r in rows if r["blade_touch_pts"] > 0],
            "scutum_touch_frames": [r["frame"] for r in rows if r["scutum_touch_pts"] > 0],
            "scutum_touch_pts_max": max(r["scutum_touch_pts"] for r in rows),
            "wrist_max_deg": [max(r["wrist_L"] for r in rows), max(r["wrist_R"] for r in rows)],
            "foot_slip_mm": slip, "foot_bone_min_z_mm": floor, "loop_bone_gap_mm": loop,
            "tip_min_z": min(r["tip_z"] for r in rows)}
    return summ, rows


def clear_shield(doc, want=0.03, rounds=5):
    """Where the scutum's board comes within `want` of the body (the front knee in a lunge, the
    chest in the run), move the shield hand away from the body that much (smoothed over frames),
    re-import, measure again. The grip on the hand is not touched."""
    from mathutils import kdtree
    vg = _dominant_bones()
    keep = np.array([not any(b.startswith(s_) for s_ in SHIELD_SKIP) for b in vg])
    sword_arm = np.array([any(b.startswith(s_) for s_ in ARM_R) for b in vg])
    a, b = doc["frame_range"]
    pushed = np.zeros((b - a + 1, 3))
    for rnd in range(rounds):
        need = np.zeros((b - a + 1, 3))
        worst = 0.0
        for f in range(a, b + 1):
            sc.frame_set(f)
            dg = bpy.context.evaluated_depsgraph_get()
            ev = body.evaluated_get(dg)
            me = ev.to_mesh()
            co = np.array([v.co[:] for v in me.vertices])
            ev.to_mesh_clear()
            mw = np.array(body.matrix_world)
            co = co @ mw[:3, :3].T + mw[:3, 3]
            # the board's outer face (the shield's local -Y) and the body's left (+X turned with the shield)
            out_n = -np.array(scutum.matrix_world.to_3x3() @ Vector((0, 1, 0)))
            out_n[2] = 0.0
            out_n = unit(out_n)
            left = unit(np.array([-out_n[1], out_n[0], 0.0])) * -1.0
            if left[0] < 0:
                left = -left
            for sel, direction in ((keep & ~sword_arm, out_n), (sword_arm, left)):
                pts = co[sel]
                kd = kdtree.KDTree(len(pts))
                for i, c in enumerate(pts):
                    kd.insert(c, i)
                kd.balance()
                deficit = 0.0
                for pt in scutum_points():
                    c, i, d = kd.find(pt)
                    deficit = max(deficit, want - d)
                if deficit > 0:
                    need[f - a] += direction * deficit
                    worst = max(worst, deficit)
        if not need.any():
            break
        mag = np.linalg.norm(need, axis=1)
        hw = 3
        held = np.array([need[max(0, i - hw):i + hw + 1][np.argmax(mag[max(0, i - hw):i + hw + 1])] for i in range(len(need))])
        ker = np.exp(-0.5 * (np.arange(-5, 6) / 2.5) ** 2)
        ker /= ker.sum()
        sm = np.stack([np.convolve(np.concatenate([np.full(5, held[0, j]), held[:, j], np.full(5, held[-1, j])]), ker, "same")[5:-5]
                       for j in range(3)], 1) * 1.25
        if doc.get("loop"):              # the same push on the first and last frame: still a loop
            m_ = 0.5 * (sm[0] + sm[-1])
            ramp = np.linspace(0.0, 1.0, len(sm))[:, None]
            sm = sm + (1.0 - ramp) * (m_ - sm[0]) + ramp * (m_ - sm[-1])
        pushed += sm
        for k in doc["keys"]:
            i = k["frame"] - a
            k["p"]["hand_L"] = r3(np.array(k["p"]["hand_L"]) + sm[i])
            if "arm_L" in k.get("pole", {}):
                k["pole"]["arm_L"] = r3(np.array(k["pole"]["arm_L"]) + sm[i])
        put_on_rig(doc["name"], doc)
        print(f"SHIELD CLEAR {doc['name']} round {rnd + 1}: worst {worst * 1000:.0f} mm, pushed up to "
              f"{np.linalg.norm(pushed, axis=1).max() * 1000:.0f} mm")
    return round(float(np.linalg.norm(pushed, axis=1).max()) * 1000, 1)


# ---------------------------------------------------------------- export (the two fixes of march_stop_draw)
def export_clip(name):
    out = os.path.join(PACK, "clips_glb", f"{name}.glb")
    raw = out + ".blender_axes.glb"
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.export_scene.gltf(filepath=raw, use_selection=True, export_animations=True,
                              export_force_sampling=True)
    turned = sbones.to_body_frames(raw, BODY_GLB, out, keep=name)
    os.remove(raw)
    return out, turned


def _gl(co):
    return (co.x, co.z, -co.y)


_KD = None


def game_check(name, clip_glb, frames):
    """VatBake's skinning of body.glb with the exported clip against Blender's mesh, and where the
    props sit in the game's hand sockets (must be march_stop_draw's grip_game)."""
    global _KD
    from mathutils import kdtree
    jb, bb = sbones.read_glb(BODY_GLB)
    A = jb["meshes"][jb["nodes"][sbones._skinned_node(jb)]["mesh"]]["primitives"][0]["attributes"]
    gpos = sbones.accessor(jb, bb, A["POSITION"]).astype(float)
    me = body.data
    if _KD is None:
        kd = kdtree.KDTree(len(me.vertices))
        for v in me.vertices:
            kd.insert(_gl(v.co), v.index)
        kd.balance()
        _KD = np.array([kd.find(p)[1] for p in gpos])
    ts = [f / float(FPS) for f in frames]
    sk = sbones.skin_check(BODY_GLB, clip_glb, ts)
    out = {"body_mm": {}, "grip_mm": {}, "grip_deg": {}}
    hv = None
    for f, t in zip(frames, ts):
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        ev = body.evaluated_get(dg)
        mm = ev.to_mesh()
        ref = np.array([_gl(body.matrix_world @ mm.vertices[int(i)].co) for i in _KD])
        ev.to_mesh_clear()
        e = np.linalg.norm(sk[t] - ref, axis=1) * 1000
        if hv is None:      # the folded sheathed hilt is not compared (it is ~0 in both)
            hv = np.zeros(len(e), bool)
        out["body_mm"][f] = round(float(np.percentile(e, 99.9)), 2)
        G = sbones.node_globals(BODY_GLB, clip_glb, t)
        for ob, key in ((gladius, "gladius"), (scutum, "scutum")):
            g = GRIP_GAME[key]
            Gh = G[g["bone"]].copy()
            Gh[:3, :3] /= np.linalg.norm(Gh[:3, :3], axis=0)[None, :]
            Pm = np.array(C4 @ ob.matrix_world @ C4.inverted())
            loc = np.linalg.inv(Gh) @ Pm
            x, y, z, w = g["q_xyzw"]
            want = np.array(Matrix.LocRotScale(Vector(g["p"]), Quaternion((w, x, y, z)), None))
            dp = float(np.linalg.norm(loc[:3, 3] - want[:3, 3])) * 1000
            Rl = loc[:3, :3] / np.linalg.norm(loc[:3, :3], axis=0)[None, :]
            dr = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(Rl.T @ want[:3, :3]) - 1) / 2))))
            out["grip_mm"][key] = round(max(out["grip_mm"].get(key, 0.0), dp), 2)
            out["grip_deg"][key] = round(max(out["grip_deg"].get(key, 0.0), dr), 2)
    out["body_mm_max"] = max(out["body_mm"].values())
    return out


# ---------------------------------------------------------------- preview (Cycles, CPU)
STAGE = {}


def stage():
    if STAGE:
        return STAGE
    bpy.ops.mesh.primitive_plane_add(size=40.0, location=(0, 0, 0))
    ground = bpy.context.active_object
    gmat = bpy.data.materials.new("Ground")
    gmat.use_nodes = True
    nt = gmat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    chk = nt.nodes.new("ShaderNodeTexChecker")
    chk.inputs["Scale"].default_value = 40.0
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
    cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    target = bpy.data.objects.new("CamTarget", None)
    sc.collection.objects.link(target)
    tc = cam.constraints.new("TRACK_TO")
    tc.target = target
    tc.track_axis = "TRACK_NEGATIVE_Z"
    tc.up_axis = "UP_Y"
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = int(os.environ.get("HASTATUS_SAMPLES", "12"))
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 3
    sc.render.resolution_x, sc.render.resolution_y = 640, 360
    sc.render.resolution_percentage = 100
    sc.view_settings.view_transform = "AgX"
    sc.render.image_settings.file_format = "PNG"
    STAGE.update(cam=cam, target=target)
    return STAGE


PASSES = [("side", Vector((-3.4, -0.25, 1.15)), 38.0), ("q34", Vector((-2.4, -2.7, 1.45)), 38.0)]


def render_clip(name, doc, frames=None, follow=False):
    st = stage()
    cam, target = st["cam"], st["target"]
    a, b = doc["frame_range"]
    frames = [f for f in frames if a <= f <= b] if frames else list(range(a, b + 1))
    root = os.path.join("/tmp", "hastatus_frames", name)
    if os.path.isdir(root):
        shutil.rmtree(root)
    cy = {}
    y = None
    for f in range(a, b + 1):
        sc.frame_set(f)
        h = _bone_w("hips")
        ty = h.y if follow else 0.0
        y = ty if y is None else y + (ty - y) * 0.25
        cy[f] = y
    outs = {}
    for tag, off, lens in PASSES:
        cam.data.lens = lens
        d = os.path.join(root, tag)
        os.makedirs(d, exist_ok=True)
        for i, f in enumerate(frames):
            sc.frame_set(f)
            target.location = Vector((0.0, cy[f] - 0.15, 0.85))
            cam.location = Vector((off.x, cy[f] + off.y, off.z))
            sc.render.filepath = os.path.join(d, f"{i + 1:04d}.png")
            bpy.ops.render.render(write_still=True)
        outs[tag] = d
    return outs


def make_video(name, outs, loops=1):
    os.makedirs(OUT_PREV, exist_ok=True)
    mp4 = os.path.join(OUT_PREV, f"hastatus_{name}.mp4")
    parts = []
    for tag, _o, _l in PASSES:
        for _ in range(loops):
            parts.append(os.path.join(outs[tag], "%04d.png"))
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    for p in parts:
        cmd += ["-framerate", str(FPS), "-i", p]
    cmd += ["-filter_complex", "".join(f"[{i}]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=1[v]",
            "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", mp4]
    subprocess.run(cmd, check=True)
    return mp4


def make_sheet(name, outs, n_tiles=8):
    d = outs["q34"]
    files = sorted(os.listdir(d))
    pick = [files[int(round(i * (len(files) - 1) / (n_tiles - 1)))] for i in range(n_tiles)]
    tmp = os.path.join("/tmp", "hastatus_frames", name, "sheet")
    os.makedirs(tmp, exist_ok=True)
    for i, fn in enumerate(pick):
        shutil.copyfile(os.path.join(d, fn), os.path.join(tmp, f"{i + 1:04d}.png"))
    png = os.path.join(OUT_PREV, f"hastatus_{name}_sheet.png")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "1", "-i", os.path.join(tmp, "%04d.png"),
                    "-vf", "scale=480:-1,tile=4x2", "-frames:v", "1", png], check=True)
    return png


# ---------------------------------------------------------------- the clips
def blade_dir_now():
    sc.frame_set(sc.frame_current)
    bpy.context.view_layer.update()
    return np.array(blade_points()[1])


def hand_turn_to(side, want_dir, guard_doc_frame=1):
    """World rotation that turns the hand (with the prop in it) so the gladius blade points along
    want_dir, measured on the guard."""
    return rot_between(BLADE_GUARD, want_dir)


def clip_guard():
    return base_guard(4.0), {}


def clip_idle():
    d = api.breathing_stance(arm.name, style="ease", seconds=5.0, import_anim=False, load=BATTLE_KIT,
                             live=LIVE, spring=1.0)["doc"]
    RL = rz(70.0)                                          # the scutum turned to the left side, face out
    RR = rot_between(BLADE_GUARD, unit([-0.18, -0.62, -0.76]))  # point down and forward, off the thigh
    k0 = d["keys"][0]
    for k in d["keys"]:
        R = rot_slerp(trunk_rot(k["p"], k0["p"]), 0.8)
        k.setdefault("orient", {})
        k["orient"]["hand_L"] = orient_rot(G_OR["hand_L"], R @ RL)
        k["orient"]["hand_R"] = orient_rot(G_OR["hand_R"], R @ RR)
        k["p"]["hand_L"] = r3(np.array(k["p"]["hand_L"]) + np.array([0.07, -0.04, 0.10]))
        k["p"]["hand_R"] = r3(np.array(k["p"]["hand_R"]) + np.array([-0.07, -0.08, 0.06]))
    return d, {}


def clip_run():
    r = api.walk(arm.name, in_place=True, gait="combat_run", weapon_carry="gladius_low", shield_carry="front",
                 load=BATTLE_KIT, live=LIVE, import_anim=False)
    d = r["doc"]
    RR = rot_between(BLADE_GUARD, unit([-0.26, -0.90, -0.30]))  # low carry: the point ahead, off the thigh
    k0 = d["keys"][0]
    for k in d["keys"]:
        R = rot_slerp(trunk_rot(k["p"], k0["p"]), 0.8)
        k.setdefault("orient", {})
        k["orient"]["hand_L"] = orient_rot(G_OR["hand_L"], R)
        k["orient"]["hand_R"] = orient_rot(G_OR["hand_R"], R @ RR)
        k["p"]["hand_R"] = r3(np.array(k["p"]["hand_R"]) + np.array([-0.04, 0.0, 0.0]))
    return d, {"speed_mps": r.get("speed_mps")}


STRIKE = {"slash": "cut", "thrust": "thrust", "bash": "shield_bash"}


def clip_strike(name):
    G = base_guard(4.0)
    S = api.strike(STRIKE[name], armature=arm.name, import_anim=False)
    over, ph = S["doc"], S["phases"]
    r0 = ph["recovery"][0] + 4
    # the scutum stays up in front through a sword stroke (the template's off hand pulls back to the
    # hip, a gesture for a small shield); in the bash it is the weapon and moves as the template has it
    doc = layer(G, over, n_tail=8, ret0=r0, ret_len=26, step=("foot_L", 3, 16, 0.05), name=name,
                travel=0.72, step_scale=0.75, keep_hands_rel=() if name == "bash" else ("hand_L",))
    doc["phases"] = ph
    doc["events"] = [dict(e, kind=name) for e in over.get("events", [])]
    doc["phases"]["back_to_guard"] = [r0, r0 + 26]
    return doc, {}


def clip_impact():
    G = base_guard(4.0)
    H = api.combat_move("hit", "front", armature=arm.name, import_anim=False, pose="guard", strength=2.2)["doc"]
    n = H["frame_range"][1]
    doc = layer(G, H, n_tail=6, ret0=n + 1, ret_len=1, step=None, name="impact")
    doc["events"] = H.get("events", [])
    doc["loop"] = False
    return doc, {}


def unit_scales(keep=("Scabbard", "SheathedHilt")):
    """The ragdoll bake leaves a few % of scale on the limbs (and VatBake skins with the clip's scale):
    drop every scale channel but the scabbard bones' and set the bones back to scale 1."""
    act = arm.animation_data.action
    names = []
    for pb in arm.pose.bones:
        if pb.name in keep:
            continue
        pb.scale = (1.0, 1.0, 1.0)
        names.append(f'pose.bones["{pb.name}"].scale')
    try:
        for fc in list(act.fcurves):
            if fc.data_path in names:
                act.fcurves.remove(fc)
    except AttributeError:      # Blender 5 layered actions
        for layer in act.layers:
            for strip in layer.strips:
                for cb in strip.channelbags:
                    for fc in list(cb.fcurves):
                        if fc.data_path in names:
                            cb.fcurves.remove(fc)
    bpy.context.view_layer.update()


FLOOR_PARTS = {"LeftFoot": (("LeftFoot", "LeftToeBase"), 90), "RightFoot": (("RightFoot", "RightToeBase"), 90),
               "Head_d": (("Head_d",), 35)}


def turn_parts_off_floor(f0, f1, floor=0.004):
    """Kneeling and lying, the ragdoll keeps the ankles at the guard's angle, so the toes go straight
    into the floor; on his back the helmet's crest does. Hinge each foot (and, a little, the head)
    about its joint, the least turn that keeps its skin above the floor (keyed on every frame)."""
    vg = {g.name: g.index for g in body.vertex_groups}
    dom = {}
    for v in body.data.vertices:
        if v.groups:
            g = max(v.groups, key=lambda g: g.weight)
            dom.setdefault(g.group, []).append(v.index)
    idx = {b: np.array(sum((dom.get(vg[n], []) for n in names if n in vg), []), int)
           for b, (names, _) in FLOOR_PARTS.items()}
    turned = {b: 0 for b in FLOOR_PARTS}
    Wm = np.array(body.matrix_world)
    for f in range(f0, f1 + 1):
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        ev = body.evaluated_get(dg)
        mm = ev.to_mesh()
        co = np.empty(len(mm.vertices) * 3)
        mm.vertices.foreach_get("co", co)
        ev.to_mesh_clear()
        co = (Wm @ np.c_[co.reshape(-1, 3), np.ones(len(co) // 3)].T)[:3].T
        for b, (names, cap) in FLOOR_PARTS.items():
            pb = arm.pose.bones[b]
            pb.rotation_mode = "QUATERNION"
            W = arm.matrix_world @ pb.matrix
            piv = np.array(W.translation)
            ax = np.array(W.to_3x3().col[0]).astype(float)
            ax /= np.linalg.norm(ax)
            P = co[idx[b]] - piv
            if P.size == 0 or P[:, 2].min() + piv[2] >= floor:
                pb.keyframe_insert("rotation_quaternion", frame=f)
                continue
            best = None
            for a in sorted(range(-cap, cap + 1, 2), key=abs):
                R = np.array(Matrix.Rotation(math.radians(a), 3, Vector(ax)))
                zmin = float((P @ R.T)[:, 2].min() + piv[2])
                if best is None or zmin > best[1] + 1e-4:
                    best = (a, zmin)
                if zmin >= floor:
                    best = (a, zmin)
                    break
            a = best[0]
            Rm = Matrix.Rotation(math.radians(a), 4, Vector(ax))
            Wn = Matrix.Translation(Vector(piv)) @ Rm @ Matrix.Translation(Vector(-piv)) @ W
            loc0 = pb.location.copy()
            pb.matrix = arm.matrix_world.inverted() @ Wn
            pb.location = loc0
            pb.scale = (1.0, 1.0, 1.0)
            pb.keyframe_insert("rotation_quaternion", frame=f)
            turned[b] = max(turned[b], abs(a))
        bpy.context.view_layer.update()
    return turned


def lift_body_to_floor(f0, f1, floor=0.0, cap=0.10):
    """The ragdoll's capsules are thinner than the mesh, so heels and the back can go a few cm into the
    floor: raise the hips by what the lowest skin vertex lacks (smoothed over frames, keyed)."""
    pb = arm.pose.bones[M["hips"]]
    lack = {}
    # fingers (a hand pinned under the body) and the crest are left out: lifting the whole body for them
    # would float it; the head is already turned off the floor
    skip = {g.index for g in body.vertex_groups if g.name.startswith(("mixamorig:", "Head"))}
    use = np.array([not v.groups or max(v.groups, key=lambda g: g.weight).group not in skip
                    for v in body.data.vertices])
    for f in range(f0, f1 + 1):
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        ev = body.evaluated_get(dg)
        mm = ev.to_mesh()
        co = np.empty(len(mm.vertices) * 3)
        mm.vertices.foreach_get("co", co)
        ev.to_mesh_clear()
        z = (np.array(body.matrix_world) @ np.c_[co.reshape(-1, 3), np.ones(len(co) // 3)].T)[2]
        z[~use] = 1e9
        lack[f] = max(0.0, floor - float(z.min()))
    fs = sorted(lack)
    raw = np.array([lack[f] for f in fs])
    lift = np.minimum(cap, np.maximum(raw, np.convolve(np.pad(raw, 3, mode="edge"), np.ones(7) / 7, mode="valid")))
    for f, dz in zip(fs, lift):
        sc.frame_set(f)
        bpy.context.view_layer.update()
        if dz > 0:
            M_ = pb.matrix.copy()
            M_.translation.z += dz      # armature space is z-up, no rotation on the armature object
            pb.matrix = M_
            pb.scale = (1.0, 1.0, 1.0)
            bpy.context.view_layer.update()
        pb.keyframe_insert("location", frame=f)
    return round(float(raw.max()) * 1000, 1)


def keep_blade_above_floor(f0, f1, clear=0.025):
    """After the fall the gladius would go into the ground with the hand that holds it: turn the hand
    about the wrist, the least that keeps the blade's tip `clear` above the floor (keyed)."""
    pb = arm.pose.bones[M["hand_R"]]
    pb.rotation_mode = "QUATERNION"
    lifted = []
    for f in range(f0, f1 + 1):
        sc.frame_set(f)
        bpy.context.view_layer.update()
        pts, d = blade_points()
        root = gladius.matrix_world @ Vector((0, 0, 0))
        tip = pts[-1]
        L = (tip - root).length
        if tip.z >= clear:
            pb.keyframe_insert("rotation_quaternion", frame=f)
            continue
        want_z = max(0.0, min(0.95, (clear - root.z) / max(L, 1e-6)))
        hor = Vector((d.x, d.y, 0.0))
        if hor.length < 1e-6:
            hor = Vector((1.0, 0.0, 0.0))
        nd = hor.normalized() * math.sqrt(1.0 - want_z * want_z) + Vector((0, 0, want_z))
        q = d.rotation_difference(nd)
        W = arm.matrix_world @ pb.matrix
        piv = W.translation.copy()
        Wn = Matrix.Translation(piv) @ q.to_matrix().to_4x4() @ Matrix.Translation(-piv) @ W
        loc0 = pb.location.copy()
        pb.matrix = arm.matrix_world.inverted() @ Wn
        # pb.matrix also writes a (not keyed, so held on every frame) location / scale: keep only the turn
        pb.location = loc0
        pb.scale = (1.0, 1.0, 1.0)
        bpy.context.view_layer.update()
        pb.keyframe_insert("rotation_quaternion", frame=f)
        lifted.append(f)
    return lifted


def clip_death():
    G = base_guard(4.0)
    H = api.combat_move("hit", "front", armature=arm.name, import_anim=False, pose="guard", strength=1.8)["doc"]
    H["keys"] = [k for k in H["keys"] if k["frame"] <= 14]
    H["frame_range"] = [1, 14]
    doc = layer(G, H, n_tail=0, ret0=999, ret_len=1, step=None, name="death")
    doc["events"] = H.get("events", [])
    doc["loop"] = False

    def after(d):
        res = api.ragdoll_fall(arm.name, start=8, blend=5, pin=3, settle=1.7)
        unit_scales()
        d["frame_range"] = [1, int(res["end"])]
        d["ragdoll"] = {k: res[k] for k in ("start", "end", "rest_frame", "max_jump_deg") if k in res}
        sc.frame_start, sc.frame_end = 1, int(res["end"])
        d["parts_turned_deg"] = turn_parts_off_floor(int(res["start"]), int(res["end"]))
        d["body_lifted_mm"] = lift_body_to_floor(int(res["start"]), int(res["end"]))
        d["sword_lifted_frames"] = keep_blade_above_floor(int(res["start"]), int(res["end"]))
        print("RAGDOLL:", d["ragdoll"], "parts turned", d["parts_turned_deg"], "body lifted", d["body_lifted_mm"], "mm, sword lifted on", len(d["sword_lifted_frames"]), "frames")
    return doc, {"after": after}


BUILD = {"guard": clip_guard, "idle": clip_idle, "run": clip_run, "impact": clip_impact, "death": clip_death,
         "slash": lambda: clip_strike("slash"), "thrust": lambda: clip_strike("thrust"),
         "bash": lambda: clip_strike("bash")}
MODE = {"idle": "loop", "guard": "loop", "run": "loop", "slash": "loop", "thrust": "loop", "bash": "loop",
        "impact": "once", "death": "once"}

# the gladius direction in the guard (the hand turns for other carries are measured from it)
_gd = base_guard(4.0)
put_on_rig("guard", _gd)
sc.frame_set(1)
BLADE_GUARD = blade_dir_now()
print("BLADE IN GUARD:", np.round(BLADE_GUARD, 3))

STILLS = [int(x) for x in ARGS[ARGS.index("--stills") + 1].split(",")] if "--stills" in ARGS else None
NO_EXPORT = "--no-export" in ARGS
REPORT = {}
for name in CLIPS:
    if name not in BUILD:
        print("SKIP (not built yet):", name)
        continue
    doc, extra = BUILD[name]()
    doc["name"] = name
    put_on_rig(name, doc)
    shield_push = clear_shield(doc) if name != "death" else None
    if extra.get("after"):
        extra["after"](doc)
    summ, rows = audit(name, doc)
    summ["shield_hand_pushed_mm"] = shield_push
    print("AUDIT:", json.dumps(summ))
    rep = {"audit": summ}
    if not NO_EXPORT:
        doc_out = copy.deepcopy(doc)
        doc_out["vat_mode"] = MODE[name]
        doc_out["grip_game"] = GRIP_GAME
        doc_out["extra_bones"] = {sbones.SCAB_BONE: "at rest", sbones.HILT_BONE: "scale 1e-4 (the gladius is in the hand)"}
        with open(os.path.join(PACK, "clips_json", f"{name}.json"), "w", encoding="utf-8") as fh:
            json.dump(doc_out, fh, indent=1)
        glb, turned = export_clip(name)
        a, b = doc["frame_range"]
        gc = game_check(name, glb, sorted(set([a, (a + b) // 4, (a + b) // 2, 3 * (a + b) // 4, b])))
        gc["axes_fixed_deg"] = round(turned, 1)
        print("GAME CHECK:", json.dumps(gc))
        rep["game"] = gc
    if STILLS or RENDER:
        outs = render_clip(name, doc, frames=STILLS, follow=(name == "death"))
        rep["frames_dir"] = outs
        if RENDER and not STILLS:
            rep["video"] = make_video(name, outs, loops=4 if name == "run" else 1)
            rep["sheet"] = make_sheet(name, outs)
    REPORT[name] = rep
    os.makedirs(os.path.join(PACK, "previews"), exist_ok=True)
    with open(os.path.join(PACK, "previews", f"{name}_check.json"), "w", encoding="utf-8") as fh:
        json.dump({"summary": rep, "frames": rows}, fh, indent=1)
if RENDER and not STILLS and len(REPORT) > 1:
    vids = [REPORT[n_]["video"] for n_ in ALL if n_ in REPORT and REPORT[n_].get("video")]
    lst = os.path.join("/tmp", "hastatus_frames", "all.txt")
    with open(lst, "w") as fh:
        fh.write("".join(f"file '{v}'\n" for v in vids))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                    os.path.join(OUT_PREV, "hastatus_combat_all.mp4")], check=True)
print("REPORT:", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "frames_dir"} for k, v in REPORT.items()}))
