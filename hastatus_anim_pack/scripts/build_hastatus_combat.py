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
from cascadeur_lite import api, animio, grip as cgrip, gamepack as gp, poses, fallfix  # noqa: E402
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


OLD_FRAME = {}      # item -> (scale k, model point at the copy's origin, axes D): copy local = D @ (k * (v - o))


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
    OLD_FRAME["scutum"] = (scale, Vector((cx, gy, gz)), Matrix.Identity(3))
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
    D = Matrix(((1, 0, 0), (0, 1, 0), (0, 0, sgn)))
    if not wide_x:
        D = Matrix(((0, 1, 0), (-1, 0, 0), (0, 0, 1))) @ D
    OLD_FRAME["gladius"] = (k, Vector((cx, cy, zg)), D)
    ob["guard_z"] = 0.0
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
    root = gladius.matrix_world @ Vector((0, 0, gladius.get("guard_z", 0.0)))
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
                              export_force_sampling=True, export_frame_range=True, export_anim_slide_to_zero=True)
    turned = sbones.to_body_frames(raw, BODY_GLB, out, keep=name)
    os.remove(raw)
    return out, turned


def _gl(co):
    return (co.x, co.z, -co.y)


_KD = None


def game_check(name, clip_glb, frames):
    """VatBake's skinning of body.glb with the exported clip against Blender's mesh, and where the
    game's props sit in the game's hand sockets (must be props.gd's formula, 0 mm / 0 deg)."""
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
    ts = [(f - frames[0]) / float(FPS) for f in frames]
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
        for key, ob in GAME_PROPS.items():
            Gh = G[gp.ITEMS[key]["socket"]].copy()
            Gh[:3, :3] /= np.linalg.norm(Gh[:3, :3], axis=0)[None, :]
            Pm = np.array(C4 @ ob.matrix_world @ C4.inverted())
            loc = np.linalg.inv(Gh) @ Pm
            want = np.array(XF[key])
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


def load_final(glb, a):
    """0.45: the storyboard shows what the game gets: the exported clip (after every post-export pass
    on the .glb: hold_hand, clear_props, depop, fix_fall) keyed back onto the scene rig from frame a.
    Each bone takes the same world deformation as the game's skinning (gamepack, glTF space -> C4)."""
    Bg = GBODY
    clip = gp.Clip(glb, Bg)
    c4i = C4.inverted()
    ibm = {i: Bg.ibm[k] for k, i in enumerate(Bg.joints)}     # the game skins with G @ ibm
    Wa = arm.matrix_world.copy()
    Wai = Wa.inverted()
    na = bpy.data.actions.new(os.path.basename(glb)[:-4] + "_final")
    arm.animation_data.action = na
    for f in range(clip.n_frames):
        G = poses.globals_of(Bg, Bg.locals_at(clip, f / gp.FPS))
        Pm = {}
        for b_ in arm.data.bones:
            k = Bg.names.get(b_.name)
            if k is None or k not in ibm:
                continue
            D = c4i @ Matrix((np.asarray(G[k], float) @ ibm[k]).tolist()) @ C4   # glTF -> Blender world
            Pm[b_.name] = Wai @ D @ Wa @ b_.matrix_local
        for b_ in arm.data.bones:
            if b_.name not in Pm:
                continue
            if b_.parent and b_.parent.name in Pm:
                B = (b_.parent.matrix_local.inverted() @ b_.matrix_local).inverted() @ Pm[b_.parent.name].inverted() @ Pm[b_.name]
            else:
                B = b_.matrix_local.inverted() @ Pm[b_.name]
            pb = arm.pose.bones[b_.name]
            pb.rotation_mode = "QUATERNION"
            pb.location, pb.rotation_quaternion, pb.scale = B.decompose()
            for path in ("location", "rotation_quaternion", "scale"):
                pb.keyframe_insert(path, frame=a + f)
    sc.frame_set(a)
    bpy.context.view_layer.update()
    return clip.n_frames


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


def make_sheet(name, outs, n_tiles=8, both=False):
    if both:   # top row 3/4 front, bottom row side, every rendered frame
        tmp = os.path.join("/tmp", "hastatus_frames", name, "sheet")
        os.makedirs(tmp, exist_ok=True)
        k = 0
        for tag in ("q34", "side"):
            for fn in sorted(os.listdir(outs[tag])):
                k += 1
                shutil.copyfile(os.path.join(outs[tag], fn), os.path.join(tmp, f"{k:04d}.png"))
        cols = k // 2
        png = os.path.join(OUT_PREV, f"hastatus_{name}_sheet.png")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "1", "-i", os.path.join(tmp, "%04d.png"),
                        "-vf", f"scale=400:-1,tile={cols}x2", "-frames:v", "1", png], check=True)
        return png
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
        root = gladius.matrix_world @ Vector((0, 0, gladius.get("guard_z", 0.0)))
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
        # the floor (whole body on the sole floor, no part under it) and the sword above the ground
        # are done by the game pass over the whole clip, so the standing frames before the fall too
        print("RAGDOLL:", d["ragdoll"])
    return doc, {"after": after}


# ---------------------------------------------------------------- game-ready pass (18 Dec review)
# The game seats props one way for every clip (scripts/props.gd, ported in cascadeur_lite.gamepack):
# the real prop_01 / prop_02 models in the hand sockets by a fixed formula. The clips are built with
# the old prop copies (their placement is what the shield clearance and the blade checks were tuned
# on); this pass then moves the hands so the game's placement puts the real props where the copies
# were, spreads the sword hand's twist into the forearm, keeps trunk/neck/clavicles in the game's
# joint limits, stands the feet on the sole floor, cuts strikes to ~1 s, and starts/ends every
# combat clip on the exact guard frame.
GBODY = gp.Body(BODY_GLB)
GLIM = gp.Limits(GBODY)
FLOOR_Z = gp.FLOOR                       # body.glb gltf Y == Blender world Z (the armature is identity)
E_ALL = {}
for _b in arm.data.bones:
    if _b.name in GBODY.names:
        E_ALL[_b.name] = (arm.matrix_world @ _b.matrix_local).inverted() @ C4.inverted() @ game_rest(_b.name)


def game_global(name):
    G = C4 @ (arm.matrix_world @ arm.pose.bones[name].matrix) @ E_ALL[name]
    t, q, _s = G.decompose()
    return Matrix.LocRotScale(t, q, None)


def game_local_q(name):
    pb = arm.pose.bones[name]
    q = game_global(pb.parent.name).to_quaternion().inverted() @ game_global(name).to_quaternion()
    return np.array([q.x, q.y, q.z, q.w])


def set_game_local_q(name, qx):
    pb = arm.pose.bones[name]
    Gp, Gb = game_global(pb.parent.name), game_global(name)
    R = Gp.to_quaternion() @ Quaternion((qx[3], qx[0], qx[1], qx[2]))
    W = C4.inverted() @ Matrix.LocRotScale(Gb.translation, R, None) @ E_ALL[name].inverted()
    pb.matrix = arm.matrix_world.inverted() @ W
    bpy.context.view_layer.update()


def guard_z_of(ob):
    """Bottom of the cross-guard on the model's long axis (Z), hilt on top."""
    co = np.array([v.co[:] for v in ob.data.vertices])
    z0, z1 = co[:, 2].min(), co[:, 2].max()
    n = 48
    edges = np.linspace(z0, z1, n + 1)
    w = np.array([max(np.ptp(s[:, 0]), np.ptp(s[:, 1])) if len(s) else 0.0
                  for s in (co[(co[:, 2] >= edges[i]) & (co[:, 2] <= edges[i + 1])] for i in range(n))])
    gi = int(np.argmax(w))
    lo = gi
    while lo > 0 and w[lo - 1] > 0.6 * w[gi]:
        lo -= 1
    return float(edges[lo])


def import_game_prop(item, path):
    ob = import_one(path)
    ob.name = item.capitalize() + "Game"
    co = np.array([C4.to_3x3() @ v.co for v in ob.data.vertices])       # the model's own (gltf) axes
    lo, hi = co.min(0), co.max(0)
    XF[item] = Matrix(gp.prop_xf(item, lo, hi).tolist())
    d = gp.ITEMS[item]
    h = hi[1] - lo[1]
    GRIP_C[item] = C4.inverted().to_3x3() @ Vector((lo[0] + 0.5 * (hi[0] - lo[0]), lo[1] + h * d["grip"],
                                                    lo[2] + 0.5 * (hi[2] - lo[2])))
    if item == "gladius":
        ob["guard_z"] = guard_z_of(ob)
    ob.hide_render = True
    return ob


XF, GRIP_C = {}, {}
GAME_PROPS = {"gladius": import_game_prop("gladius", GLADIUS_GLB), "scutum": import_game_prop("scutum", SCUTUM_GLB)}
OLD_PROPS = {"gladius": gladius, "scutum": scutum}
SIDE = {"gladius": "R", "scutum": "L"}
print("GAME PROPS:", {k: [round(x, 4) for x in np.array(v)[:3, 3]] for k, v in XF.items()},
      "gladius guard z", round(GAME_PROPS["gladius"]["guard_z"], 3))


def use_props(which):
    """Point the checks and the render at the old copies or at the game's props."""
    global gladius, scutum, SCUTUM_PTS
    src = OLD_PROPS if which == "old" else GAME_PROPS
    gladius, scutum = src["gladius"], src["scutum"]
    SCUTUM_PTS = None
    for d_, show in ((OLD_PROPS, which == "old"), (GAME_PROPS, which != "old")):
        for ob in d_.values():
            ob.hide_render = not show
            ob.hide_viewport = not show


def seat_game_props():
    """Parent the game's props to their socket bones by the game's formula (current frame)."""
    for item, ob in GAME_PROPS.items():
        sock = gp.ITEMS[item]["socket"]
        world = C4.inverted() @ hand_game(sock) @ XF[item] @ C4
        ob.parent = None
        ob.parent = arm
        ob.parent_type = "BONE"
        ob.parent_bone = sock
        bpy.context.view_layer.update()
        ob.matrix_world = world
        bpy.context.view_layer.update()


def game_prop_target(item):
    """World matrix (Blender) of the game prop that puts it where the old copy is now: same turn,
    the grip point of the real model on the same point of the copy."""
    k, o, D = OLD_FRAME[item]
    Wo = OLD_PROPS[item].matrix_world
    t, q, _s = Wo.decompose()
    Wo = Matrix.LocRotScale(t, q, None)
    R = Wo.to_3x3() @ D
    c = GRIP_C[item]
    gw = Wo @ (D @ ((c - o) * k))
    Wn = R.to_4x4()
    Wn.translation = gw - R @ c
    return Wn


CUR_CLIP = {"name": ""}
# idle and run carry the gladius point forward-down beside the leg (the game's grip puts the blade
# out of the thumb side of the fist, so a point straight down would need a wrist the game does not
# allow): (deg below horizontal, deg out to the right)
CARRY = {"idle": (50.0, 14.0), "run": (32.0, 16.0)}


def carry_target(item, Wn):
    if item != "gladius" or CUR_CLIP["name"] not in CARRY:
        return Wn
    down, out = (math.radians(x) for x in CARRY[CUR_CLIP["name"]])
    R = Wn.to_3x3().normalized()
    cur = (R @ Vector((0, 0, -1))).normalized()            # the blade, guard -> tip
    h = Vector((-math.sin(out), -math.cos(out), 0.0))       # forward (-Y), out to the right (-X)
    want = (h * math.cos(down) + Vector((0, 0, -1)) * math.sin(down)).normalized()
    q = cur.rotation_difference(want)
    gc = Wn @ GRIP_C[item]
    return Matrix.Translation(gc) @ q.to_matrix().to_4x4() @ Matrix.Translation(-gc) @ Wn


def hand_for_prop(item, Wn):
    """The socket hand's world matrix (Blender pose bone) that seats the game prop at Wn."""
    sock = gp.ITEMS[item]["socket"]
    H = (C4 @ Wn @ C4.inverted()) @ XF[item].inverted()
    t, q, _s = H.decompose()
    E = E_FIX[sock]
    te, qe, _se = E.decompose()
    return C4.inverted() @ Matrix.LocRotScale(t, q, None) @ Matrix.LocRotScale(te, qe, None).inverted()


TWIST_OK = 16.0
_TWIST_PREV = {}


def spread_twist(side, Hw):
    """Hand twist past the wrist's +-20 deg goes into the forearm (+-90): turn the forearm about its
    own axis and give the hand back its world turn Hw. The turn changes smoothly from frame to frame
    (no pops). Returns the hand twist left (deg)."""
    hd, fa = M["hand_" + side], M["forearm_" + side]
    pbe, pbf = arm.pose.bones[hd], arm.pose.bones[fa]
    pbh = arm.pose.bones[cgrip.hand_bone(arm, side)]
    W = arm.matrix_world
    Wf0 = W @ pbf.matrix
    rel = (W @ pbe.matrix).inverted() @ (W @ pbh.matrix)

    def put(ang):
        Wf = Wf0.copy()
        ax = (Wf.to_3x3() @ Vector((0, 1, 0))).normalized()
        piv = Wf.translation.copy()
        pbf.matrix = W.inverted() @ (Matrix.Translation(piv) @ Matrix.Rotation(ang, 4, ax) @ Matrix.Translation(-piv) @ Wf)
        bpy.context.view_layer.update()
        pbe.matrix = W.inverted() @ Hw @ rel.inverted()
        bpy.context.view_layer.update()
        return GLIM.angles(hd, game_local_q(hd))[2], GLIM.excess(fa, game_local_q(fa))

    prev = _TWIST_PREV.get(side, 0.0)
    tw0 = GLIM.angles(hd, game_local_q(hd))[2]
    cands = [0.0, prev]
    if abs(tw0) > TWIST_OK:
        cands += [math.radians(sg * (abs(tw0) - 0.6 * TWIST_OK)) for sg in (1.0, -1.0)]
    best = None
    for ang in cands:
        t2, ex = put(ang)
        score = max(0.0, abs(t2) - TWIST_OK) + 3.0 * ex + 0.25 * abs(math.degrees(ang - prev))
        if best is None or score < best[0]:
            best = (score, ang, t2)
    # a step toward the best, at most 12 deg a frame: the forearm turns, it does not jump
    ang = prev + max(-math.radians(12), min(math.radians(12), best[1] - prev))
    t2, _ex = put(ang)
    _TWIST_PREV[side] = ang
    return t2


TRUNK = ("Spine", "Spine1", "Spine2", "Neck", "Head_d", "LeftShoulder", "RightShoulder")


def clamp_trunk(bones=TRUNK, margin=1.0):
    """Trunk, neck, head and clavicles pulled into the game's joint limits (root first)."""
    worst = 0.0
    for bn in bones:
        if bn not in GLIM.J:
            continue
        q = game_local_q(bn)
        ex = GLIM.excess(bn, q)
        if ex > 0.5:
            worst = max(worst, ex)
            set_game_local_q(bn, GLIM.clamp(bn, q, margin))
    return worst


_FOOT_IDX = {}


def foot_points(side):
    """Skinned foot + toe vertices (the game's way: body.glb rest x the current pose), world Z up."""
    if side not in _FOOT_IDX:
        names = GBODY.descendants(("Left" if side == "L" else "Right") + "Foot")
        mask = np.isin(GBODY.dominant, sorted(names))
        used = np.unique(GBODY.jnt[mask][GBODY.w[mask] > 0])
        nodes = [GBODY.joints[k] for k in used]
        _FOOT_IDX[side] = (mask, [(i, GBODY.j["nodes"][i].get("name", "")) for i in nodes])
    mask, nodes = _FOOT_IDX[side]
    g = list(GBODY.rest_g)
    for i, nm in nodes:
        if nm in E_ALL:
            g[i] = np.array(game_global(nm))
    V = GBODY.skin(g, mask)          # gltf
    return np.column_stack([V[:, 0], -V[:, 2], V[:, 1]])     # -> Blender


def toe_off_floor(side, floor):
    """Bend the toes up (the least turn) where the toe skin would go under the floor."""
    pb = arm.pose.bones[("Left" if side == "L" else "Right") + "ToeBase"]
    W = arm.matrix_world
    z0 = float(foot_points(side)[:, 2].min())
    if z0 >= floor:
        return 0.0
    W0 = (W @ pb.matrix).copy()
    ax = (W0.to_3x3() @ Vector((1, 0, 0))).normalized()
    piv = W0.translation.copy()
    best = (z0, 0.0)
    for deg in range(4, 61, 4):
        for sgn in (1.0, -1.0):
            R = Matrix.Translation(piv) @ Matrix.Rotation(math.radians(sgn * deg), 4, ax) @ Matrix.Translation(-piv)
            pb.matrix = W.inverted() @ R @ W0
            bpy.context.view_layer.update()
            z = float(foot_points(side)[:, 2].min())
            if z > best[0] + 1e-4:
                best = (z, sgn * deg)
        if best[0] >= floor:
            break
    R = Matrix.Translation(piv) @ Matrix.Rotation(math.radians(best[1]), 4, ax) @ Matrix.Translation(-piv)
    pb.matrix = W.inverted() @ R @ W0
    bpy.context.view_layer.update()
    return best[1]


# ---- the clip as per-frame pose snapshots (local TRS of every pose bone)
def snapshot(a, b):
    S = []
    for f in range(a, b + 1):
        sc.frame_set(f)
        S.append({pb.name: tuple(x.copy() for x in pb.matrix_basis.decompose()) for pb in arm.pose.bones})
    return S


def apply_pose(P):
    for pb in arm.pose.bones:
        if pb.name in P:
            t, q, s = P[pb.name]
            pb.rotation_mode = "QUATERNION"
            pb.location, pb.rotation_quaternion, pb.scale = t, q, s
    bpy.context.view_layer.update()


def read_pose():
    return {pb.name: tuple(x.copy() for x in pb.matrix_basis.decompose()) for pb in arm.pose.bones}


def mix_pose(A, B, u):
    out = {}
    for n in A:
        ta, qa, sa = A[n]
        tb, qb, sb = B.get(n, A[n])
        out[n] = (ta.lerp(tb, u), qa.slerp(qb, u) if qa.dot(qb) >= 0 else qa.slerp(-qb, u), sa.lerp(sb, u))
    return out


def sample_S(S, x):
    """Pose at fractional index x (0-based) of the snapshot list."""
    x = min(max(x, 0.0), len(S) - 1.0)
    i = int(math.floor(x))
    if i >= len(S) - 1:
        return S[-1]
    return mix_pose(S[i], S[i + 1], x - i)


def write_action(S, name):
    """A fresh action: every pose bone keyed on every frame 1..len(S) (nothing past the clip)."""
    if arm.animation_data is None:
        arm.animation_data_create()
    old = arm.animation_data.action
    for a_ in list(bpy.data.actions):          # the exporter names the animation after the action
        if a_.name == name or a_.name.startswith(name + "."):
            a_.name = "_old_" + a_.name
    act = bpy.data.actions.new(name)
    arm.animation_data.action = act
    if old is not None:
        bpy.data.actions.remove(old)
    act.name = name
    n = len(S)
    frames = np.arange(1, n + 1, dtype=np.float32)
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        if pb.name not in S[0]:
            continue
        cols = {"location": [S[i][pb.name][0] for i in range(n)],
                "rotation_quaternion": [S[i][pb.name][1] for i in range(n)],
                "scale": [S[i][pb.name][2] for i in range(n)]}
        qs = cols["rotation_quaternion"]
        for i in range(1, n):                       # one hemisphere: no 360 spins between keys
            if qs[i].dot(qs[i - 1]) < 0:
                qs[i] = -qs[i]
        for path, vals in cols.items():
            dim = 4 if path == "rotation_quaternion" else 3
            for c in range(dim):
                dp = f'pose.bones["{pb.name}"].{path}'
                fc = act.fcurve_ensure_for_datablock(arm, dp, index=c, group_name=pb.name)
                fc.keyframe_points.clear()
                fc.keyframe_points.add(n)
                co = np.empty(2 * n, np.float32)
                co[0::2] = frames
                co[1::2] = [v[c] for v in vals]
                fc.keyframe_points.foreach_set("co", co)
                fc.keyframe_points.foreach_set("interpolation", [1] * n)     # LINEAR
                fc.update()
    sc.frame_start, sc.frame_end = 1, n
    sc.frame_set(1)
    bpy.context.view_layer.update()
    return act


def warp_strike(S, contact, src_end, seconds=1.0, frac=0.55):
    """One strike, once: the source's [first, contact] into [0, frac * seconds], [contact, src_end]
    into the rest; ends where the source is back in the guard."""
    n = int(round(seconds * FPS)) + 1
    tc = frac * (n - 1)
    out = []
    for i in range(n):
        x = (contact - 1) * (i / tc) if i <= tc else (contact - 1) + (src_end - contact) * ((i - tc) / (n - 1 - tc))
        out.append(sample_S(S, x))
    return out, (lambda f_src: 1 + (f_src - 1) * tc / (contact - 1) if f_src <= contact
                 else 1 + tc + (f_src - contact) * (n - 1 - tc) / max(1e-6, src_end - contact))


def blend_ends(S, P0, n_in=7, n_out=9, start=True, end=True):
    """Frame 1 and the last frame exactly P0 (the guard's first frame), eased into the clip."""
    n = len(S)
    out = list(S)
    for i in range(n):
        w = 0.0
        if start and i < n_in:
            w = max(w, 0.5 * (1 + math.cos(math.pi * i / n_in)))
        if end and i > n - 1 - n_out:
            w = max(w, 0.5 * (1 + math.cos(math.pi * (n - 1 - i) / n_out)))
        if w > 0:
            out[i] = mix_pose(S[i], P0, w)
    return out


def lift_hips(S, dz):
    """Add dz (world Z, per frame) to the root's location."""
    hb = arm.data.bones[M["hips"]]
    R = (arm.matrix_world @ hb.matrix_local).to_3x3().normalized()
    out = []
    for P, d in zip(S, dz):
        P = dict(P)
        t, q, s_ = P[hb.name]
        P[hb.name] = (t + R.inverted() @ Vector((0, 0, float(d))), q, s_)
        out.append(P)
    return out


# ---- where the hand goes: the game's prop placement fixes the hand's turn; the hand's place and the
# elbow are chosen so the wrist stays near straight (the game's wrist limits), the prop stays out
# of the body, and the prop moves as little as it can from where the clip had it
CAPS = gp.capsules(GBODY)
_CAP_BONES = sorted({c[0] for c in CAPS} | {c[1] for c in CAPS if c[1]})
OWN_ARM = {"L": ("LeftArm", "LeftForeArm_d"), "R": ("RightArm", "RightForeArm")}
ITEM_PTS = {}
for _it, _ob in GAME_PROPS.items():
    _co = np.array([v.co[:] for v in _ob.data.vertices])
    ITEM_PTS[_it] = _co[::max(1, len(_co) // 400)]
UP_BONE = {"L": "LeftArm", "R": "RightArm"}


def cap_globals():
    """0.45: game globals of every bone (numpy, by node index) and the skinned body.glb surface
    with its vertex normals: props are checked against the skin, not capsules (their After 0.44, 1)."""
    g = [None] * len(GBODY.j["nodes"])
    for bn in E_ALL:
        g[GBODY.names[bn]] = np.array(game_global(bn))
    for i in range(len(g)):
        if g[i] is None:
            g[i] = GBODY.rest_g[i]
    V = GBODY.skin(g)
    return {"g": g, "V": V, "N": gp.vertex_normals(V, GBODY.tris)}


SKIN_KEEP = {s_: ~gp.skin_skip_mask(GBODY, "RightHand" if s_ == "R" else "LeftHand") for s_ in "LR"}


def cap_depth(g, P_gl, skip):
    """Deepest point of P_gl (gl, body space) under the skin; the holding hand/forearm (of the side
    whose arm is in `skip`) and the scabbard do not count."""
    side = "L" if "LeftArm" in skip else "R"
    return gp.skin_depth(g["V"], g["N"], np.asarray(P_gl, float), keep=SKIN_KEEP[side])[0]


def _hand_dir_local(side):
    """The hand's pointing direction (wrist -> middle finger root) in the grip bone's axes."""
    hd = arm.pose.bones[M["hand_" + side]]
    mid = next(c for c in hd.children if "Middle1" in c.name)
    gh = arm.pose.bones[cgrip.hand_bone(arm, side)]
    W = arm.matrix_world
    d = (W @ mid.head) - (W @ hd.head)
    return ((W @ gh.matrix).to_3x3().normalized().inverted() @ d).normalized()


HAND_DIR = {}
OFFS = {"L": [(f, u, l) for f in (0.0, 0.04, 0.08, 0.12, 0.16, 0.20, 0.24, 0.28)
              for u in (-0.20, -0.15, -0.10, -0.05, 0.0, 0.05) for l in (-0.05, 0.0, 0.05)],
        "R": [(f, u, l) for f in (-0.04, 0.0, 0.04, 0.08) for u in (-0.04, 0.0, 0.04)
              for l in (-0.06, -0.03, 0.0, 0.03, 0.06)]}
W_OFF = {"L": 3.0, "R": 25.0}          # how much moving the prop away from the clip's place costs
OFFS["R_carry"] = [(f, u, l) for f in (-0.04, 0.0, 0.04, 0.08) for u in (-0.04, 0.0, 0.04, 0.08)
                   for l in (-0.04, 0.0, 0.04, 0.08, 0.12)]
BEND_OK = 24.0
# the gladius may turn about its own blade (the edge's lean is free in a thrust, nearly so in a cut):
# that lets the fist sit so the wrist is near straight and the twist stays in the forearm's range
ROLLS = (-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0)
ROLL_W = {"slash": 0.02}               # cost per deg^2 of turning the edge from the clip's (default 0.005)
TWIST_SOFT = 50.0                      # hand + forearm twist (deg) over this costs
_TW_SIGN = {}


def roll_prop(item, Wn, deg):
    if not deg:
        return Wn
    R = Wn.to_3x3().normalized()
    ax = (R @ Vector((0, 0, -1))).normalized()
    gc = Wn @ GRIP_C[item]
    return Matrix.Translation(gc) @ Matrix.Rotation(math.radians(deg), 4, ax) @ Matrix.Translation(-gc) @ Wn


def _twist_now(side):
    hd, fa = M["hand_" + side], M["forearm_" + side]
    return GLIM.angles(hd, game_local_q(hd))[2] + GLIM.angles(fa, game_local_q(fa))[2]


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def _alpha(s, e, p, X):
    """Turn (deg) of the hand's X about the forearm, from the elbow's hinge axis."""
    f = p - e
    if f.length < 1e-6:
        return None
    f = f.normalized()
    h = (e - s).cross(p - e)
    if h.length < 1e-4:
        return None
    h = (h - f * h.dot(f)).normalized()
    x = X - f * X.dot(f)
    if x.length < 1e-6:
        return None
    x = x.normalized()
    a = math.degrees(h.angle(x))
    return -a if h.cross(x).dot(f) < 0 else a


def twist_sign(side):
    """+1 or -1: how the game's twist angles go when the forearm turns about itself."""
    if side in _TW_SIGN:
        return _TW_SIGN[side]
    fa = arm.pose.bones[M["forearm_" + side]]
    W = arm.matrix_world
    keep = fa.matrix.copy()
    t0 = _twist_now(side)
    Wf = W @ fa.matrix
    ax = (Wf.to_3x3() @ Vector((0, 1, 0))).normalized()
    piv = Wf.translation.copy()
    fa.matrix = W.inverted() @ (Matrix.Translation(piv) @ Matrix.Rotation(math.radians(10), 4, ax) @ Matrix.Translation(-piv) @ Wf)
    bpy.context.view_layer.update()
    t1 = _twist_now(side)
    fa.matrix = keep
    bpy.context.view_layer.update()
    _TW_SIGN[side] = 1.0 if _wrap(t1 - t0) >= 0 else -1.0
    print("TWIST SIGN", side, _TW_SIGN[side], round(_wrap(t1 - t0), 2))
    return _TW_SIGN[side]


def arm_options(side, item, Wn, g):
    """Score the hand's place (prop moved by an offset in its own axes), the gladius' turn about its
    blade and the elbow's swing: returns a list of
    (cost, offset(world Vector), elbow(world Vector), bend deg, depth m, roll deg)."""
    W = arm.matrix_world
    up, lo, end, hand = cgrip._arm_chain(arm, side)
    s = W @ up.head
    e0 = W @ lo.head
    w0 = W @ end.head
    Lu, Lf = (e0 - s).length, (w0 - e0).length
    if side not in HAND_DIR:
        HAND_DIR[side] = _hand_dir_local(side)
    # the twist now (clip's pose) and its hinge angle: the twist a new arm needs is measured from it
    hb = arm.pose.bones[cgrip.hand_bone(arm, side)]
    Xc = (W @ hb.matrix).to_3x3().normalized() @ Vector((1, 0, 0))
    a_cur = _alpha(s, e0, w0, Xc)
    t_cur = _twist_now(side)
    tsg = twist_sign(side)
    R = Wn.to_3x3().normalized()
    fwd = (R @ (C4.inverted().to_3x3() @ Vector((0, 0, 1)))).normalized() if item == "scutum" else Vector((0, -1, 0))
    upv = Vector((0, 0, 1))
    lat = fwd.cross(upv).normalized()
    sgn = 1.0 if side == "L" else -1.0
    torso = [g["g"][GBODY.names[b]][:3, 3] for b in ("Hips", "Spine2")]
    out = []
    phis = np.linspace(-math.pi, math.pi, 36, endpoint=False)
    grid = OFFS["R_carry"] if (side == "R" and CUR_CLIP["name"] in CARRY) else OFFS[side]
    w_off = 8.0 if (side == "R" and CUR_CLIP["name"] in CARRY) else W_OFF[side]
    rolls = ROLLS if item == "gladius" else (0.0,)
    rw = ROLL_W.get(CUR_CLIP["name"], 0.005)
    for rl in rolls:
        Wr = roll_prop(item, Wn, rl)
        Hw = hand_for_prop(item, Wr)
        Hr = Hw.to_3x3().normalized()
        hdir = (Hr @ HAND_DIR[side]).normalized()
        Xh = Hr @ Vector((1, 0, 0))
        P = np.array([Wr @ Vector(p) for p in ITEM_PTS[item][::4]])     # a quarter of the points to rank options
        P_gl = np.column_stack([P[:, 0], P[:, 2], -P[:, 1]])
        for f_, u_, l_ in grid:
            off = fwd * f_ + upv * u_ + lat * l_
            p = Hw.translation + off
            D = (p - s).length
            if D > Lu + Lf - 0.01 or D < abs(Lu - Lf) + 0.02:
                continue
            n = (p - s) / D
            a = (Lu * Lu - Lf * Lf + D * D) / (2 * D)
            r = math.sqrt(max(0.0, Lu * Lu - a * a))
            c = s + n * a
            u1 = (e0 - c) - n * (e0 - c).dot(n)
            u1 = u1.normalized() if u1.length > 1e-6 else n.orthogonal().normalized()
            u2 = n.cross(u1)
            best = None
            for ph in phis:
                e = c + r * (math.cos(ph) * u1 + math.sin(ph) * u2)
                fdir = (p - e).normalized()
                bend = math.degrees(fdir.angle(hdir))
                cost = max(0.0, bend - BEND_OK) ** 2 * 0.2
                # the elbow out at the side and not above the shoulder; near where the clip had it
                if sgn * (e.x - s.x) < -0.03:
                    cost += 400 * (-0.03 - sgn * (e.x - s.x)) ** 2 * 100
                if e.z > s.z + 0.05:
                    cost += 400 * (e.z - s.z - 0.05) ** 2 * 100
                if a_cur is not None:
                    ac = _alpha(s, e, p, Xh)
                    if ac is not None:
                        T = t_cur + tsg * _wrap(ac - a_cur)
                        cost += 0.03 * max(0.0, abs(T) - TWIST_SOFT) ** 2
                e_gl = np.array([e.x, e.z, -e.y])
                dt = min(float(gp._seg_dist(e_gl[None, :], torso[0], torso[1])[0]), 9.0)
                if dt < 0.17:
                    cost += 4000 * (0.17 - dt) ** 2
                cost += 0.5 * abs(ph) / math.pi
                if best is None or cost < best[0]:
                    best = (cost, e, bend, math.cos(ph) * u1 + math.sin(ph) * u2)
            off_gl = np.array([off.x, off.z, -off.y])
            dep = cap_depth(g, P_gl + off_gl[None, :], OWN_ARM[side])
            cost = (best[0] + w_off * (f_ * f_ + u_ * u_ + l_ * l_) * 100
                    + 200000 * max(0.0, dep + 0.002) ** 2 + rw * rl * rl)
            out.append((cost, off, best[1], best[2], dep, rl, best[3]))
    out.sort(key=lambda x: x[0])
    return out


def prop_depth_at(item, side, Wn, off, g):
    P = np.array([Wn @ Vector(p) for p in ITEM_PTS[item]])
    P_gl = np.column_stack([P[:, 0], P[:, 2], -P[:, 1]]) + np.array([off.x, off.z, -off.y])[None, :]
    return cap_depth(g, P_gl, OWN_ARM[side])


def push_out(item, side, Wns, offs, gs, rounds=2):
    """After smoothing: frames where the prop still goes into the body get a push (the shortest of
    a few directions), spread over the frames around them."""
    sgn = 1.0 if side == "L" else -1.0
    offs = [Vector(o) for o in offs]
    for _r in range(rounds):
        bumps = []
        for Wn, off, g in zip(Wns, offs, gs):
            dep = prop_depth_at(item, side, Wn, off, g)
            if dep <= 0.003:
                bumps.append(Vector())
                continue
            R = Wn.to_3x3().normalized()
            fwd = (R @ (C4.inverted().to_3x3() @ Vector((0, 0, 1)))).normalized() if item == "scutum" else Vector((0, -1, 0))
            best = None
            for d in (fwd, Vector((sgn, 0, 0)), Vector((0, 0, 1)), Vector((0, 0, -1)), Vector((0, 1, 0))):
                for k in range(1, 9):
                    v = d * (0.01 * k)
                    if prop_depth_at(item, side, Wn, off + v, g) <= 0.001:
                        if best is None or v.length < best.length:
                            best = v
                        break
            bumps.append(best if best is not None else Vector())
        if all(b.length == 0 for b in bumps):
            break
        n = len(bumps)
        dil = []
        for i in range(n):          # each push held over +-2 frames, then smoothed
            win = [bumps[k] for k in range(max(0, i - 2), min(n, i + 3))]
            dil.append(list(max(win, key=lambda v: v.length)))
        dil = _smooth_series(dil, 1.2)
        offs = [o + Vector(b) for o, b in zip(offs, dil)]
    return [list(o) for o in offs]


POLE_LOCAL = {}


def swing_pole(side, p, pole):
    """Turn the upper arm about the shoulder -> wrist line so the elbow points along `pole` (a
    direction across that line). The elbow's current direction comes from the upper arm's own
    axes (learnt on a bent arm), so a near straight arm does not flip its roll."""
    W = arm.matrix_world
    up, lo, _end, _hand = cgrip._arm_chain(arm, side)
    s = W @ up.head
    e0 = W @ lo.head
    n = (p - s).normalized()
    Wu = W @ up.matrix
    U = Wu.to_3x3().normalized()
    v0 = (e0 - s) - n * (e0 - s).dot(n)
    if v0.length > 0.04:
        POLE_LOCAL[side] = U.inverted() @ v0.normalized()
    elif side in POLE_LOCAL:
        v = U @ POLE_LOCAL[side]
        v0 = v - n * v.dot(n)
    v1 = pole - n * pole.dot(n)
    if v0.length < 1e-5 or v1.length < 1e-5:
        return
    ang = v0.normalized().angle(v1.normalized())
    if v0.cross(v1).dot(n) < 0:
        ang = -ang
    up.matrix = W.inverted() @ (Matrix.Translation(s) @ Matrix.Rotation(ang, 4, n) @ Matrix.Translation(-s) @ Wu)
    bpy.context.view_layer.update()


def swing_elbow(side, p, e_want):
    """Turn the upper arm about the shoulder -> wrist line so the elbow's plane holds e_want."""
    W = arm.matrix_world
    up, lo, _end, _hand = cgrip._arm_chain(arm, side)
    s = W @ up.head
    e0 = W @ lo.head
    n = (p - s).normalized()
    v0 = (e0 - s) - n * (e0 - s).dot(n)
    v1 = (e_want - s) - n * (e_want - s).dot(n)
    if v0.length < 1e-5 or v1.length < 1e-5:
        return
    ang = v0.normalized().angle(v1.normalized())
    if v0.cross(v1).dot(n) < 0:
        ang = -ang
    Wu = W @ up.matrix
    up.matrix = W.inverted() @ (Matrix.Translation(s) @ Matrix.Rotation(ang, 4, n) @ Matrix.Translation(-s) @ Wu)
    bpy.context.view_layer.update()


_ALL_IDX = None


def body_min_z():
    """Lowest skinned vertex of the whole body, the game's skinning, Blender Z."""
    global _ALL_IDX
    if _ALL_IDX is None:
        _ALL_IDX = [(i, GBODY.j["nodes"][i].get("name", "")) for i in GBODY.joints]
    g = list(GBODY.rest_g)
    for i, nm in _ALL_IDX:
        if nm in E_ALL:
            g[i] = np.array(game_global(nm))
    return float(GBODY.skin(g)[:, 1].min())


def depop(S, thresh=20.0, sigma=1.4, rounds=6, skip=()):
    """Spread any per-frame turn over `thresh` deg (a pop) over the frames around it."""
    S = [dict(P) for P in S]
    n = len(S)
    for bn in S[0]:
        if bn in skip:
            continue
        for _r in range(rounds):
            qs = [S[i][bn][1] for i in range(n)]
            for i in range(1, n):
                if qs[i].dot(qs[i - 1]) < 0:
                    qs[i] = -qs[i]
            bad = [i for i in range(1, n) if math.degrees(qs[i - 1].rotation_difference(qs[i]).angle) > thresh]
            if not bad:
                break
            hit = set()
            for i in bad:
                hit.update(range(max(0, i - 3), min(n, i + 3)))
            new = {}
            for i in hit:
                acc, ws = [0.0] * 4, 0.0
                for k in range(max(0, i - 5), min(n, i + 6)):
                    w = math.exp(-0.5 * ((k - i) / sigma) ** 2)
                    acc = [a + w * b for a, b in zip(acc, qs[k])]
                    ws += w
                new[i] = Quaternion(acc).normalized()
            for i, q in new.items():
                t, _q, sc_ = S[i][bn]
                S[i][bn] = (t, q, sc_)
    return S


LIMITED = [b for b in ("Spine", "Spine1", "Spine2", "Neck", "Head_d", "LeftShoulder", "RightShoulder",
                       "LeftArm", "RightArm", "LeftForeArm_d", "RightForeArm", "LeftHand_d", "RightHand_d",
                       "LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg", "LeftFoot", "RightFoot")]


LEG_B = {"L": ("LeftUpLeg", "LeftLeg", "LeftFoot"), "R": ("RightUpLeg", "RightLeg", "RightFoot")}
HEEL_UP_MAX = 22.0              # a foot standing on its ball keeps its heel at most this high
NO_HEEL_CAP = ("run", "death", "bash")  # a run (and the bash lunge) pushes off the ball with the heel far up; that stays
_FOOT_REST = {}


def _turn_bone(pb, piv, v0, v1):
    W = arm.matrix_world
    q = v0.rotation_difference(v1)
    Wb = W @ pb.matrix
    pb.matrix = W.inverted() @ (Matrix.Translation(piv) @ q.to_matrix().to_4x4() @ Matrix.Translation(-piv) @ Wb)
    bpy.context.view_layer.update()


def leg_reach(side, a2, Rf):
    """Two-bone leg: the ankle to a2 (world), the knee kept in its own plane, the foot turned Rf."""
    up, lo, ft = (arm.pose.bones[n] for n in LEG_B[side])
    W = arm.matrix_world
    s = W @ up.head
    k = W @ lo.head
    a = W @ ft.head
    Lu, Ll = (k - s).length, (a - k).length
    d = a2 - s
    D = max(abs(Lu - Ll) + 1e-3, min(d.length, Lu + Ll - 1e-4))
    n = d.normalized()
    x = (Lu * Lu - Ll * Ll + D * D) / (2 * D)
    r = math.sqrt(max(0.0, Lu * Lu - x * x))
    pole = (k - s) - n * (k - s).dot(n)
    pole = pole.normalized() if pole.length > 1e-4 else Vector((0, -1, 0))
    _turn_bone(up, s, k - s, (s + n * x + pole * r) - s)
    k = W @ lo.head
    a = W @ ft.head
    _turn_bone(lo, k, a - k, (s + n * D) - k)
    a = W @ ft.head
    ft.matrix = W.inverted() @ Matrix.LocRotScale(a, Rf.to_quaternion(), (W @ ft.matrix).to_scale())
    bpy.context.view_layer.update()


def heel_up(side):
    """How far (deg) the foot is turned heel-up from its rest (flat) turn."""
    ft = arm.pose.bones[LEG_B[side][2]]
    W3 = arm.matrix_world.to_3x3()
    if side not in _FOOT_REST:
        b = arm.data.bones[ft.name]
        _FOOT_REST[side] = math.asin(max(-1.0, min(1.0, (W3 @ (b.matrix_local.to_3x3() @ Vector((0, 1, 0)))).normalized().z)))
    d = ((arm.matrix_world @ ft.matrix).to_3x3() @ Vector((0, 1, 0))).normalized()
    return math.degrees(_FOOT_REST[side] - math.asin(max(-1.0, min(1.0, d.z))))


def plant_foot(side, floor, cap=True, only_cap=False):
    """One foot onto the floor: a planted foot on tiptoe lowers its heel about the ball (to
    HEEL_UP_MAX), toes under the floor bend up, and what is still under comes up on the leg.
    Returns (heel deg lowered, toe deg, m raised)."""
    W = arm.matrix_world
    ft = arm.pose.bones[LEG_B[side][2]]
    toe = arm.pose.bones[("Left" if side == "L" else "Right") + "ToeBase"]
    lowered = 0.0
    if cap:
        hu = heel_up(side)
        if hu > HEEL_UP_MAX and float(foot_points(side)[:, 2].min()) < floor + 0.03:
            Wf = (W @ ft.matrix).copy()
            ball = W @ toe.head
            ax = (Wf.to_3x3() @ Vector((1, 0, 0))).normalized()
            best = None
            for sg in (1.0, -1.0):
                R = Matrix.Translation(ball) @ Matrix.Rotation(math.radians(sg * (hu - HEEL_UP_MAX)), 4, ax) @ Matrix.Translation(-ball)
                Fd = R @ Wf
                dz = (Fd.to_3x3() @ Vector((0, 1, 0))).normalized().z
                if best is None or dz > best[0]:
                    best = (dz, Fd)
            leg_reach(side, best[1].translation, best[1].to_3x3().normalized())
            lowered = hu - heel_up(side)
    if only_cap:
        return lowered, 0.0, 0.0
    tb = abs(toe_off_floor(side, floor))
    z = float(foot_points(side)[:, 2].min())
    raised = 0.0
    if z < floor:
        Wf = W @ ft.matrix
        leg_reach(side, Wf.translation + Vector((0, 0, floor - z)), Wf.to_3x3().normalized())
        raised = floor - z
    return lowered, tb, raised


def plant_pass(S, cap=True, loop=False, lift=True):
    """The feet on the floor (game sole floor), frame by frame. The hips come up only by what
    both feet lack (a foot in the air or on the floor keeps the hips where they are); each foot
    then reaches the floor on its own leg. No frame has both feet hanging over the floor."""
    floor = FLOOR_Z + 0.001
    rep = {"heel_lowered_deg": 0.0, "toe_bent_deg": 0.0, "leg_raised_mm": 0.0}
    hip = []
    S1 = []
    for P in S:
        apply_pose(P)
        nd = []
        for s_ in "LR":
            if cap:         # heel down off tiptoe first (it changes how far the foot is under)
                lo_, _tb, _r = plant_foot(s_, floor, True, only_cap=True)
                rep["heel_lowered_deg"] = round(max(rep["heel_lowered_deg"], lo_), 1)
            nd.append(floor - float(foot_points(s_)[:, 2].min()))
        hip.append(max(0.0, min(nd)))
        S1.append(read_pose())
    hip = np.array(hip)
    if not lift or hip.max() <= 0:
        dz = np.zeros(len(S))
    elif loop:
        dz = np.full(len(S), float(np.median(hip)))
    else:
        k = np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2)
        k /= k.sum()
        dz = np.convolve(np.pad(hip, 6, mode="edge"), k, "same")[6:-6]
        dz = np.minimum(dz, hip + 0.004)        # never higher than a foot needs (no hanging)
    S1 = lift_hips(S1, dz)
    out = []
    for P in S1:
        apply_pose(P)
        for s_ in "LR":
            lo_, tb, r_ = plant_foot(s_, floor, False)
            rep["toe_bent_deg"] = round(max(rep["toe_bent_deg"], tb), 1)
            rep["leg_raised_mm"] = round(max(rep["leg_raised_mm"], r_ * 1000), 1)
        out.append(read_pose())
    rep["hips_lift_mm"] = [round(float(dz.min()) * 1000, 1), round(float(dz.max()) * 1000, 1)]
    return out, rep


def leg_reach_hinge(side, a2, Rf):
    """Two-bone leg that keeps the knee a hinge: the thigh turns as a whole frame (its line and the
    knee's axis together), so no sideways bend or twist lands on the knee; the shin then turns about
    that axis only. The knee bends the way it bent before. The foot is turned Rf."""
    up, lo, ft = (arm.pose.bones[n] for n in LEG_B[side])
    W = arm.matrix_world
    s, k, a = W @ up.head, W @ lo.head, W @ ft.head
    Lu, Ll = (k - s).length, (a - k).length
    t0, sh0 = (k - s).normalized(), (a - k).normalized()
    ax = t0.cross(sh0)
    if ax.length < 1e-3:
        ax = ((W @ up.matrix).to_3x3() @ Vector((1, 0, 0)))
    ax.normalize()
    d = a2 - s
    D = max(abs(Lu - Ll) + 1e-3, min(d.length, Lu + Ll - 1e-4))
    n = d.normalized()
    x = (Lu * Lu - Ll * Ll + D * D) / (2 * D)
    r = math.sqrt(max(0.0, Lu * Lu - x * x))
    m = ax - n * ax.dot(n)
    m = m.normalized() if m.length > 1e-4 else ax
    best = None
    for sg in (1.0, -1.0):
        kn = s + n * x + m.cross(n) * (sg * r)
        t1, sh1 = (kn - s).normalized(), (s + n * D - kn).normalized()
        sc_ = t1.cross(sh1).dot(m)
        if best is None or sc_ > best[0]:
            best = (sc_, kn, t1)
    kn, t1 = best[1], best[2]
    F0 = Matrix((t0, ax, t0.cross(ax))).transposed()
    F1 = Matrix((t1, m, t1.cross(m))).transposed()
    R1 = (F1 @ F0.transposed()).to_4x4()
    up.matrix = W.inverted() @ (Matrix.Translation(s) @ R1 @ Matrix.Translation(-s) @ (W @ up.matrix))
    bpy.context.view_layer.update()
    k1, a1 = W @ lo.head, W @ ft.head
    _turn_bone(lo, k1, a1 - k1, (s + n * D) - k1)
    a = W @ ft.head
    ft.matrix = W.inverted() @ Matrix.LocRotScale(a, Rf.to_quaternion(), (W @ ft.matrix).to_scale())
    bpy.context.view_layer.update()


FLAT_PITCH = 16.2      # body.glb rest: ankle-to-ball pitch (deg) of a foot standing flat
LAND_HEEL_MAX = 15.0   # a stepping foot is put down at most this heel-up (flat); a stance that stands
ROLL_FRAMES = 4        # higher on the ball is reached after landing, by rolling up about the ball


def step_ends(S, n_in=7, n_out=9, h=0.07, first=("R", "L"), wins=None):
    """The feet step, never slide. Each window is a step (or two, one foot after the other, so one
    foot is always on the floor): the foot comes up in an arc and is put down flat at the clip's
    own spot for it; where the clip stands that foot higher on its ball, the heel then comes up
    about the ball (the ball does not move). Between steps the feet are held exactly where they
    landed (the clip's own small drifts of a planted foot are taken out). The first and last frame
    stay the clip's (the shared guard), so the clip ends on the spot it started on."""
    n = len(S)
    out = [dict(P) for P in S]
    W = arm.matrix_world
    TOE = {"L": "LeftToeBase", "R": "RightToeBase"}

    def feet(seq, i):
        apply_pose(seq[i])
        return {s_: (W @ arm.pose.bones[LEG_B[s_][2]].matrix).copy() for s_ in "LR"}

    def balls(seq, i):
        apply_pose(seq[i])
        return {s_: (W @ arm.pose.bones[TOE[s_]].head).copy() for s_ in "LR"}

    def pitch(M, ball):
        d = ball - M.translation
        return math.degrees(math.atan2(-d.z, d.xy.length))

    def flat_of(M, ball):
        """(flat matrix, axis, angle): M turned about the ball until at most LAND_HEEL_MAX heel-up."""
        up = pitch(M, ball) - FLAT_PITCH
        if up <= LAND_HEEL_MAX:
            return M, None, 0.0
        ax = (M.to_3x3() @ Vector((1, 0, 0))).normalized()
        best = None
        for sg in (1.0, -1.0):
            ang = math.radians(sg * (up - LAND_HEEL_MAX))
            R = Matrix.Translation(ball) @ Matrix.Rotation(ang, 4, ax) @ Matrix.Translation(-ball)
            F = R @ M
            p_ = abs(pitch(F, ball) - FLAT_PITCH - LAND_HEEL_MAX)
            if best is None or p_ < best[0]:
                best = (p_, F, ang)
        return best[1], ax, best[2]

    def rolled(L_, i):                   # after landing at b flat: up onto the ball over ROLL_FRAMES
        b, Bf, B, ball, ax, ang = L_
        if ax is None or i >= b + ROLL_FRAMES:
            return B
        t = max(0.0, (i - b) / float(ROLL_FRAMES))
        t = t * t * (3 - 2 * t)
        return Matrix.Translation(ball) @ Matrix.Rotation(ang * (1 - t), 4, ax) @ Matrix.Translation(-ball) @ B

    def windows(f0, f1, order):          # two feet: the first half, then the second; one foot: all of it
        if len(order) == 1:
            other = "R" if order[0] == "L" else "L"
            return {order[0]: (f0, f1), other: (f1 + 1, f1 + 1)}
        m = (f0 + f1) // 2
        return {order[0]: (f0, m), order[1]: (m, f1)}

    if wins is None:
        wins = []
        if n_in:
            wins.append((0, n_in, first))
        if n_out:
            wins.append((n - 1 - n_out, n - 1, first[::-1]))
    jobs = [(f0, f1, windows(f0, f1, order)) for f0, f1, order in wins]

    def put(i, T):
        apply_pose(out[i])
        for s_ in "LR":
            leg_reach_hinge(s_, T[s_].translation, T[s_].to_3x3().normalized())
        out[i] = read_pose()

    land = {}
    hold = None
    for j, (f0, f1, win) in enumerate(jobs):
        A0 = feet(out, f0)
        Bs, Bb = feet(S, f1), balls(S, f1)
        moves = {}
        for s_ in "LR":
            a, b = win[s_]
            prev = land.get(s_)
            A = rolled(prev, a) if prev else A0[s_]
            if b <= f1:                  # this foot steps in this window
                Bf, ax, ang = flat_of(Bs[s_], Bb[s_])
                moves[s_] = (a, b, A, Bf, prev)
                land[s_] = (b, Bf, Bs[s_], Bb[s_], ax, ang)
            else:
                moves[s_] = (a, b, A, A, prev)
        last = min(f1 + 1, n - 1) if j + 1 < len(jobs) else n - 1
        for i in range(f0 + 1, last):
            T = {}
            for s_ in "LR":
                a, b, A, Bf, prev = moves[s_]
                if i >= b and b <= f1:
                    T[s_] = rolled(land[s_], i)
                    continue
                if i <= a:
                    T[s_] = rolled(prev, i) if prev else A
                    continue
                u = (i - a) / float(b - a)
                e = u * u * (3 - 2 * u)
                qa, qb = A.to_quaternion(), Bf.to_quaternion()
                if qa.dot(qb) < 0:
                    qb = -qb
                M = qa.slerp(qb, e).to_matrix().to_4x4()
                M.translation = A.translation.lerp(Bf.translation, e) + Vector((0, 0, h * math.sin(math.pi * u)))
                T[s_] = M
            put(i, T)
        if j + 1 < len(jobs):            # planted until the next step (a heel still coming up goes on)
            H = feet(out, f1)
            for i in range(f1 + 1, jobs[j + 1][0] + 1):
                put(i, {s_: (rolled(land[s_], i) if s_ in land else H[s_]) for s_ in "LR"})
    return out


def smooth_lift(need, base=0.0):
    held = np.array([need[max(0, k - 3):k + 4].max() for k in range(len(need))])
    ker = np.exp(-0.5 * (np.arange(-6, 7) / 2.5) ** 2)
    ker /= ker.sum()
    sm = np.convolve(np.pad(held, 6, mode="edge"), ker, "same")[6:-6]
    return np.maximum(np.maximum(sm * 1.05, need), base)


def post_floor(S, whole_body=False, pin_ends=False):
    """After blends: lift any frame whose soles (death: whole body) went under the floor, smoothly;
    pin_ends keeps the first and last frame exactly as they are (the shared guard frame)."""
    need = []
    for P in S:
        apply_pose(P)
        if whole_body:
            need.append(max(0.0, FLOOR_Z + 0.002 - body_min_z()))
        else:
            need.append(max(0.0, FLOOR_Z + 0.001 - min(float(foot_points(s_)[:, 2].min()) for s_ in "LR")))
    need = np.array(need)
    if need.max() <= 0.0:
        return S, 0.0
    dz = smooth_lift(need)
    if pin_ends:
        n = len(dz)
        ramp = np.ones(n)
        for k in range(min(4, n // 2)):
            w = k / 4.0
            ramp[k] = min(ramp[k], w)
            ramp[n - 1 - k] = min(ramp[n - 1 - k], w)
        dz = np.maximum(dz * ramp, need)
    return lift_hips(S, dz), float(dz.max())


def _smooth_series(X, sigma=2.0):
    X = np.asarray(X, float)
    if len(X) < 3:
        return X
    k = np.exp(-0.5 * (np.arange(-6, 7) / sigma) ** 2)
    k /= k.sum()
    Xp = np.pad(X, ((6, 6), (0, 0)), mode="edge")
    return np.stack([np.convolve(Xp[:, c], k, "same")[6:-6] for c in range(X.shape[1])], 1)


def game_pass(name, doc, S, guard0=None, lift0=None):
    """Per frame: trunk into the limits; both hands turned so the game's props, seated by the game's
    formula, keep the turn the clip gave the old prop copies; the hands' places and elbows chosen
    so the wrists stay near straight and the props stay out of the body (moved as little as can be
    from the clip's places, smoothly over time); the sword hand's twist into the forearm; toes off
    the floor. Then the whole clip lifted onto the sole floor. Death: every limited joint into the
    game's limits, the whole body (not only the soles) on the floor. Returns (S, report)."""
    use_props("old")
    seat_props()
    CUR_CLIP["name"] = name
    death = name == "death"
    loop = bool(doc.get("loop"))
    rep = {"trunk_clamped_deg": 0.0, "hand_miss_mm": 0.0, "twist_left_deg": [0.0, 0.0], "toe_bent_deg": 0.0,
           "prop_moved_mm": [0.0, 0.0], "wrist_bend_deg": [0.0, 0.0], "prop_depth_mm": [0.0, 0.0]}
    ITEMS_ = ("scutum", "gladius")
    # phase 1: where each hand can go on each frame (offset of the prop, elbow)
    plan = []
    for i, P in enumerate(S):
        apply_pose(P)
        if not death:
            clamp_trunk()
        g = cap_globals()
        row = {}
        for it in ITEMS_:
            Wn = carry_target(it, game_prop_target(it))
            opts = arm_options(SIDE[it], it, Wn, g)
            row[it] = (Wn, opts)
        row["g"] = g
        plan.append(row)
    choice = {}
    for it in ITEMS_:
        side = SIDE[it]
        prev, offs, elbs, rolls = None, [], [], []
        for i, row in enumerate(plan):
            Wn, opts = row[it]
            if not opts:
                offs.append([0.0, 0.0, 0.0]); elbs.append(None); rolls.append(0.0)
                continue
            best = None
            for cost, off, e, bend, dep, rl, pole in opts[:200]:
                c = cost + (0.0 if prev is None else 3000.0 * (off - prev[0]).length_squared
                            + 0.02 * math.degrees(pole.angle(prev[1])) ** 2 + 0.05 * (rl - prev[2]) ** 2)
                if best is None or c < best[0]:
                    best = (c, off, pole, bend, dep, rl)
            prev = (best[1], best[2], best[5])
            offs.append(list(best[1])); elbs.append(best[2]); rolls.append(best[5])
            j = 0 if side == "L" else 1
            rep["wrist_bend_deg"][j] = round(max(rep["wrist_bend_deg"][j], best[3]), 1)
            rep["prop_depth_mm"][j] = round(max(rep["prop_depth_mm"][j], best[4] * 1000), 1)
        offs = _smooth_series(offs, 2.0)
        rolls = [float(x[0]) for x in _smooth_series([[r] for r in rolls], 2.0)]
        Wrs = [roll_prop(it, row[it][0], rl) for row, rl in zip(plan, rolls)]
        offs = np.array(push_out(it, side, Wrs, offs, [row["g"] for row in plan]))
        if all(e is not None for e in elbs):          # the elbow's pole directions, smoothed
            elbs = [Vector(v).normalized() for v in _smooth_series([list(e) for e in elbs], 1.5)]
        if loop:                    # the cycle's ends meet
            k = min(8, len(offs) // 4)
            for m in range(k):
                w = 0.5 * (1 + math.cos(math.pi * m / k))
                mid = 0.5 * (offs[m] + offs[-1 - m])
                offs[m] = offs[m] * (1 - w) + mid * w
                offs[-1 - m] = offs[-1 - m] * (1 - w) + mid * w
                rmid = 0.5 * (rolls[m] + rolls[-1 - m])
                rolls[m] = rolls[m] * (1 - w) + rmid * w
                rolls[-1 - m] = rolls[-1 - m] * (1 - w) + rmid * w
        choice[it] = (offs, elbs, rolls)
        rep.setdefault("roll_deg", {})[it] = [round(min(rolls), 1), round(max(rolls), 1)]
        rep["prop_moved_mm"][0 if side == "L" else 1] = round(float(np.linalg.norm(offs, axis=1).max()) * 1000, 1)
    # phase 2: pose them
    _TWIST_PREV.clear()
    need = []
    out = []
    order = (list(range(max(0, len(S) - 15), len(S))) if loop else []) + list(range(len(S)))
    for n_i, i in enumerate(order):
        warm = loop and n_i < min(15, len(S))
        apply_pose(S[i])
        if not death:
            rep["trunk_clamped_deg"] = max(rep["trunk_clamped_deg"], clamp_trunk())
        for it in ITEMS_:
            side = SIDE[it]
            Wn = roll_prop(it, plan[i][it][0], choice[it][2][i])
            off = Vector(choice[it][0][i])
            Hw = hand_for_prop(it, Wn)
            Hw = Matrix.Translation(off) @ Hw
            e = choice[it][1][i]
            if e is not None:
                swing_pole(side, Hw.translation, e)
            miss = cgrip.place_hand(arm, side, Hw, f=None, iters=3)
            rep["hand_miss_mm"] = max(rep["hand_miss_mm"], round(miss * 1000, 1))
            tw = spread_twist(side, arm.matrix_world @ arm.pose.bones[cgrip.hand_bone(arm, side)].matrix)
            j = 0 if side == "L" else 1
            if not warm:
                rep["twist_left_deg"][j] = round(max(rep["twist_left_deg"][j], abs(tw)), 1)
        if warm:
            continue
        if death:
            rep["trunk_clamped_deg"] = max(rep["trunk_clamped_deg"], clamp_trunk(LIMITED))
            need.append(max(0.0, FLOOR_Z + 0.002 - body_min_z()))
        out.append(read_pose())
    if death:
        need = np.array(need)
        dz = smooth_lift(need, lift0 if lift0 is not None else 0.0)
        out = lift_hips(out, dz)
        rep["lift_mm"] = [round(float(dz.min()) * 1000, 1), round(float(dz.max()) * 1000, 1)]
        return out, rep
    # 0.44: the feet are put on the floor one by one (heel down off tiptoe, toes bent, the leg
    # reaching down or up); the hips only come up by what both feet lack
    out, frep = plant_pass(out, cap=name not in NO_HEEL_CAP, loop=loop)
    rep.update(frep)
    if loop:
        out = blend_ends(out, out[0], start=False, end=True, n_out=6)
        out, _ = plant_pass(out, cap=False, loop=False, lift=False)
    return out, rep


BUILD = {"guard": clip_guard, "idle": clip_idle, "run": clip_run, "impact": clip_impact, "death": clip_death,
         "slash": lambda: clip_strike("slash"), "thrust": lambda: clip_strike("thrust"),
         "bash": lambda: clip_strike("bash")}

# the gladius direction in the guard (the hand turns for other carries are measured from it)
_gd = base_guard(4.0)
put_on_rig("guard", _gd)
sc.frame_set(1)
BLADE_GUARD = blade_dir_now()
print("BLADE IN GUARD:", np.round(BLADE_GUARD, 3))

# what each clip is to the game (item 5/6 of the 18 Dec review)
GAME = {"guard": {"kind": "loop", "label": "Guard, scutum forward"},
        "idle": {"kind": "loop", "label": "Idle in line"},
        "run": {"kind": "loop", "label": "Run, gladius in hand"},
        "slash": {"kind": "strike", "label": "Gladius cut"},
        "thrust": {"kind": "strike", "label": "Gladius thrust under the shield"},
        "bash": {"kind": "strike", "label": "Scutum umbo punch"},
        "impact": {"kind": "once", "label": "Hit, front"},
        "death": {"kind": "death", "label": "Death, falls back"}}
COMBAT = ("slash", "thrust", "impact")      # start and end on the guard's frame 1
# 18 Dec, Vladimir: the shield bash keeps its 0.42 motion (timing, arms, shield); only its legs
# are fixed (soles on the floor, no foot under it, no tiptoe)
KEEP_MOTION = ("bash",)
STARTS_ON_GUARD = COMBAT + ("death", "bash")
# where the feet step between the guard and the clip's own stance (0-based frames, the first foot
# first): the window runs from the guard to the first frame the clip's own feet stand still (the
# strike's lunge step is taken in the same step), and back from the last such frame. Vladimir 18 Dec.
# 0.45: contact at 0.55 of the clip (their After 0.44 item 3), the windows moved with it
STEP_WINS = {"slash": [(0, 16, ("R", "L")), (21, 30, ("L", "R"))],
             "thrust": [(0, 16, ("R", "L")), (20, 30, ("L", "R"))],
             # 0.45 impact: knocked back half a step (rear foot first) and back (front foot first)
             "impact": [(1, 10, ("R", "L")), (13, 22, ("L", "R"))],
             # bash: in from the guard, its own lunge step with the left foot and back, out to the guard
             # 0.45: the tail after the contact shortened to BASH_TAIL frames (After 0.44 item 3)
             "bash": [(0, 10, ("R", "L")), (11, 18, ("L",)), (22, 27, ("L",)), (27, 34, ("L", "R"))]}
BASH_TAIL = 17
GUARD_ENDS = COMBAT + KEEP_MOTION         # first and last frame = the shared guard (bash: its timing kept, only the ends eased in)
DEATH_FRAMES = 59


def build_raw(name):
    doc, extra = BUILD[name]()
    doc["name"] = name
    use_props("old")
    put_on_rig(name, doc)
    shield_push = clear_shield(doc) if name != "death" else None
    if extra.get("after"):
        extra["after"](doc)
    return doc, extra, shield_push


def unflip_arm(S, side="R", thresh=35.0):
    """A nearly straight arm can turn its upper arm half round about its own line between two
    frames (the elbow's side is undefined there) while the hand turns back to keep the prop: two pops
    that cancel. Where the upper arm jumps more than `thresh` deg in a frame, swivel the arm about
    the shoulder-wrist line back toward the frame before (the wrist and the hand stay where they
    are, so the prop does not move). Returns (S, frames fixed)."""
    ua, fa, hd = (arm.pose.bones[M[k + "_" + side]] for k in ("upper_arm", "forearm", "hand"))
    W = arm.matrix_world
    out, fixed = [dict(S[0])], 0
    for i in range(1, len(S)):
        apply_pose(S[i])
        q_prev = out[-1][ua.name][1]
        q_now = ua.matrix_basis.to_quaternion()
        if q_now.dot(q_prev) < 0:
            q_now = -q_now
        if math.degrees(q_prev.rotation_difference(q_now).angle) <= thresh:
            out.append(S[i])
            continue
        Wa0 = W @ ua.matrix
        Wh = W @ hd.matrix
        sh = Wa0.translation.copy()
        wr = Wh.translation.copy()
        ax = (wr - sh).normalized()

        def cost(th):
            ua.matrix = W.inverted() @ (Matrix.Translation(sh) @ Matrix.Rotation(math.radians(th), 4, ax)
                                        @ Matrix.Translation(-sh) @ Wa0)
            bpy.context.view_layer.update()
            q = ua.matrix_basis.to_quaternion()
            return math.degrees(q_prev.rotation_difference(q if q.dot(q_prev) >= 0 else -q).angle)
        best = min(range(-180, 180, 5), key=cost)
        best = min((best + d * 0.5 for d in range(-10, 11)), key=cost)
        cost(best)
        hd.matrix = W.inverted() @ Wh
        bpy.context.view_layer.update()
        out.append(read_pose())
        fixed += 1
    return out, fixed


ARM_B = {"L": ("LeftArm", "LeftForeArm_d", "LeftHand_d"), "R": ("RightArm", "RightForeArm", "RightHand_d")}


def arm_reach(side, p2, Rh):
    """Two-bone arm: the wrist to p2 (world), the elbow kept in its plane, the hand turned Rh."""
    up, lo, hd = (arm.pose.bones[n] for n in ARM_B[side])
    W = arm.matrix_world
    s, k, a = W @ up.head, W @ lo.head, W @ hd.head
    Lu, Ll = (k - s).length, (a - k).length
    d = p2 - s
    D = max(abs(Lu - Ll) + 1e-3, min(d.length, Lu + Ll - 1e-4))
    n = d.normalized()
    x = (Lu * Lu - Ll * Ll + D * D) / (2 * D)
    r = math.sqrt(max(0.0, Lu * Lu - x * x))
    pole = (k - s) - n * (k - s).dot(n)
    pole = pole.normalized() if pole.length > 1e-4 else Vector((0, 0, -1))
    _turn_bone(up, s, k - s, (s + n * x + pole * r) - s)
    k, a = W @ lo.head, W @ hd.head
    _turn_bone(lo, k, a - k, (s + n * D) - k)
    a = W @ hd.head
    hd.matrix = W.inverted() @ Matrix.LocRotScale(a, Rh.to_quaternion(), (W @ hd.matrix).to_scale())
    bpy.context.view_layer.update()


def clear_props_pose(S, pairs=(("scutum", "L"), ("gladius", "R")), over=0.008):
    """Last look at the finished frames: where a prop still goes more than `over` into the body,
    its hand is moved (the shortest of a few directions, spread smoothly over the frames around)
    and the arm reaches there; the prop keeps its turn. Returns (S, {item: worst mm before})."""
    rep = {}
    for item, side in pairs:
        hd = arm.pose.bones[ARM_B[side][2]]
        W = arm.matrix_world
        sgn = 1.0 if side == "L" else -1.0
        bumps, worst = [], 0.0
        for P in S:
            apply_pose(P)
            seat_game_props()
            t, q, _s = GAME_PROPS[item].matrix_world.decompose()
            Wn = Matrix.LocRotScale(t, q, None)
            g = cap_globals()
            dep = prop_depth_at(item, side, Wn, Vector(), g)
            worst = max(worst, dep)
            best = Vector()
            if dep > over:
                R = Wn.to_3x3()
                fwd = (R @ (C4.inverted().to_3x3() @ Vector((0, 0, 1)))).normalized() if item == "scutum" else Vector((0, -1, 0))
                # 0.45 (their After 0.44 item 1): first the wrist straight away from the spine, level
                sp = W @ arm.pose.bones["Spine1"].head
                away = (W @ hd.head) - sp
                away.z = 0.0
                away = away.normalized() if away.length > 1e-4 else Vector((sgn, 0, 0))
                best, least = None, (dep, Vector())
                for d in (away, (away + Vector((0, -1, 0))).normalized(), fwd, Vector((sgn, 0, 0)),
                          Vector((0, -1, 0)), Vector((0, 0, 1)), Vector((0, 0, -1))):
                    for k in range(1, 15):
                        v = d * (0.01 * k)
                        dv = prop_depth_at(item, side, Wn, v, g)
                        if dv <= 0.003:
                            if best is None or v.length < best.length:
                                best = v
                            break
                        if dv < least[0] - 0.002:
                            least = (dv, v)
                best = best if best is not None else least[1]
            bumps.append(best)
        rep[item] = round(worst * 1000, 1)
        if all(b.length == 0 for b in bumps):
            continue
        B = np.array([list(b) for b in bumps])
        n = len(B)
        sm = np.zeros_like(B)
        for i in range(n):
            w = np.exp(-0.5 * ((np.arange(n) - i) / 1.5) ** 2)
            sm[i] = (w[:, None] * B).sum(0) / w.sum()
        for i in range(n):                  # never less than the frame itself needs
            if np.linalg.norm(B[i]) > 0 and np.linalg.norm(sm[i]) < np.linalg.norm(B[i]):
                sm[i] = B[i]
        sm[0], sm[-1] = B[0], B[-1]         # the end frames (the shared guard, a loop's seam) stay as they are
        out = []
        for P, v in zip(S, sm):
            if np.linalg.norm(v) < 1e-4:
                out.append(P)
                continue
            apply_pose(P)
            Wh = W @ hd.matrix
            arm_reach(side, Wh.translation + Vector(v.tolist()), Wh.to_3x3().normalized())
            out.append(read_pose())
        S = out
    return S, rep


def thrust_aim(S, ci, tip_h=1.05, tip_fwd=1.5, tip_side=-0.05, hips_up=0.07, n_in=8, n_out=6):
    """0.45 (their After 0.44 item 4): the thrust goes to the belly. Around the contact (0-based
    index ci) the hips sink less and the sword hand reaches so the gladius tip (the game's prop) is
    tip_h high, tip_fwd ahead of the start's hips and tip_side to the side (- = his right), the
    blade along the line from the shoulder; eased in over n_in frames, out over n_out."""
    W = arm.matrix_world
    hb = arm.pose.bones[M["hips"]]
    apply_pose(S[0])
    h0 = W @ hb.head
    Tt = Vector((h0.x + tip_side, h0.y - tip_fwd, tip_h))
    up_, lo_, hd_ = (arm.pose.bones[n_] for n_ in ARM_B["R"])
    out, rep = list(S), {"tip_before": None, "tip_after": None}

    def tip_now():
        seat_game_props()
        ob = GAME_PROPS["gladius"]
        a = W @ hd_.head
        co = [ob.matrix_world @ v.co for v in list(ob.data.vertices)[::7]]
        return max(co, key=lambda c: (c - a).length), a

    for i in range(max(1, ci - n_in), min(len(S) - 1, ci + n_out + 1)):
        if i <= ci:
            w = 0.5 * (1 - math.cos(math.pi * (i - (ci - n_in)) / n_in))
        else:
            w = 0.5 * (1 + math.cos(math.pi * (i - ci) / n_out))
        if w < 1e-3:
            continue
        P = lift_hips([S[i]], [hips_up * w])[0]
        apply_pose(P)
        T, a = tip_now()
        if i == ci:
            rep["tip_before"] = [round(T.x - h0.x, 3), round(T.y - h0.y, 3), round(T.z, 3)]
        s_ = W @ up_.head
        b = (T - a).normalized()
        u = (Tt - s_).normalized()
        q = b.rotation_difference(b.slerp(u, w) if b.dot(u) < 0.9999 else u)
        Rh = (W @ hd_.matrix).to_3x3().normalized()
        Rn = q.to_matrix() @ Rh
        Tg = T.lerp(Tt, w)
        goal = Tg - q @ (T - a)
        for _ in range(4):
            arm_reach("R", goal, Rn)
            T2, _a2 = tip_now()
            if (T2 - Tg).length < 0.008:
                break
            goal = goal + (Tg - T2)
        if i == ci:
            T3, _ = tip_now()
            rep["tip_after"] = [round(T3.x - h0.x, 3), round(T3.y - h0.y, 3), round(T3.z, 3)]
        out[i] = read_pose()
    return out, rep


IMPACT_N = 25            # 0.8 s (their After 0.44 item 5)


def _ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def turn_bone_world(name, ang, axis):
    """Turn a pose bone by `ang` (rad) about a world axis through its head (children follow)."""
    pb = arm.pose.bones[name]
    W = arm.matrix_world
    Mw = W @ pb.matrix
    h = Mw.translation.copy()
    R = Matrix.Translation(h) @ Matrix.Rotation(ang, 4, axis) @ Matrix.Translation(-h)
    pb.matrix = W.inverted() @ (R @ Mw)
    bpy.context.view_layer.update()


def impact_knockback(P0, n=IMPACT_N, back=0.17, lean=11.0, head=7.0):
    """0.45 impact (their After 0.44 item 5: it must not read as an attack): a blow on the shield
    from the front. The trunk and head jolt back at once (frames 1-4), the body is driven back half
    a step (hips +back m, the feet step after it: STEP_WINS["impact"]), holds, and comes back to the
    guard by frame n-3; the scutum stays up in front (the arms follow the trunk). Returns S."""
    W = arm.matrix_world
    hb = arm.data.bones[M["hips"]]
    Rh = (W @ hb.matrix_local).to_3x3().normalized()
    X = Vector((1.0, 0.0, 0.0))
    S = []
    for i in range(n):
        d = back * (_ease(i / 9.0) if i <= 11 else 1.0 - _ease((i - 11) / float(n - 4 - 11)))
        jolt = _ease(i / 3.0) if i <= 3 else max(0.0, 1.0 - 0.75 * _ease((i - 3) / 6.0)) if i <= 9 else \
            0.25 * (1.0 - _ease((i - 9) / float(n - 4 - 9)))
        P = dict(P0)
        t, q, s_ = P[hb.name]
        P[hb.name] = (t + Rh.inverted() @ Vector((0.0, d, 0.0)), q, s_)
        apply_pose(P)
        a = math.radians(lean) * jolt
        for bn, k in (("Spine", 0.3), ("Spine1", 0.35), ("Spine2", 0.35)):
            turn_bone_world(bn, -a * k, X)
        turn_bone_world("Neck", -math.radians(head) * jolt * 0.5, X)
        turn_bone_world("Head_d", -math.radians(head) * jolt * 0.5, X)
        S.append(read_pose())
    S[-1] = dict(P0)
    S[0] = dict(P0)
    return S


def death_fix(S):
    """Death: only the fall (no tail), no pops of the sword hand, the shield not on its edge."""
    S = S[:DEATH_FRAMES]
    hb = M["hand_R"]
    qs = [P[hb][1].copy() for P in S]
    for i in range(1, len(qs)):
        if qs[i].dot(qs[i - 1]) < 0:
            qs[i] = -qs[i]
    out = []
    for i, P in enumerate(S):         # a gaussian over the hand's turn: the ragdoll's jitter goes
        acc, wsum = Quaternion((0, 0, 0, 0)), 0.0
        for k in range(max(0, i - 4), min(len(S), i + 5)):
            w = math.exp(-0.5 * ((k - i) / 1.8) ** 2)
            acc = Quaternion([a + w * b for a, b in zip(acc, qs[k])])
            wsum += w
        P = dict(P)
        t, _q, sc_ = P[hb]
        P[hb] = (t, acc.normalized(), sc_)
        out.append(P)
    return out


def shield_flat(S, f0=20):
    """Lying on the back the scutum should lie on the ground too, not stand on its edge by the
    head: turn the left forearm (the scutum with it) so the board's face looks up."""
    fa = M["forearm_L"]
    out = []
    for i, P in enumerate(S):
        apply_pose(P)
        if i + 1 >= f0:
            seat_game_props()
            Ws = GAME_PROPS["scutum"].matrix_world
            face = (Ws.to_3x3() @ (C4.inverted().to_3x3() @ Vector((0, 0, 1)))).normalized()
            w = min(1.0, (i + 1 - f0) / 12.0)
            pbf = arm.pose.bones[fa]
            Wf = arm.matrix_world @ pbf.matrix
            ax = (Wf.to_3x3() @ Vector((0, 1, 0))).normalized()
            fp = (face - ax * face.dot(ax))
            up = Vector((0, 0, 1)) - ax * ax.z
            if fp.length > 1e-4 and up.length > 1e-4:
                ang = fp.normalized().angle(up.normalized())
                if fp.normalized().cross(up.normalized()).dot(ax) < 0:
                    ang = -ang
                ang = max(-math.radians(80), min(math.radians(80), ang)) * w
                piv = Wf.translation.copy()
                pbf.matrix = arm.matrix_world.inverted() @ (Matrix.Translation(piv) @ Matrix.Rotation(ang, 4, ax) @ Matrix.Translation(-piv) @ Wf)
                bpy.context.view_layer.update()
        out.append(read_pose())
    return out


def finish(name, doc, S):
    """S becomes the clip: a fresh action of len(S) frames, the game's props on the hands."""
    write_action(S, name)
    doc["frame_range"] = [1, len(S)]
    sc.frame_set(1)
    seat_game_props()
    use_props("game")


G0 = None
# 18 Dec, Vladimir: the guard is his reenactment guard reen_guard_k (reco_guard_ref/, the studio
# pack's own export on body.glb's skeleton, props by props.gd, soles on the floor, loop closed).
# It is taken over frame by frame (same rest pose, 0 diff), and every combat clip starts and ends
# on its frame 0.
# 0.55 (their spec 053): the head turned forward, 32 -> 3 deg against the chest, half Neck half
# Head_d (fallfix.head_forward_glb on reen_guard_k.glb, as their k34)
REF_GUARD_GLB = os.path.join(PACK, "reference", "reco_guard_ref", "reen_guard_k_head.glb")
_REF = {}


def ref_frames(path):
    """The clip of a reference GLB on our rig: per frame {bone: (t, q, s)} of matrix_basis."""
    if path in _REF:
        return _REF[path]
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path, bone_heuristic="FORTUNE")
    new = [o for o in bpy.data.objects if o not in before]
    ra = [o for o in new if o.type == "ARMATURE"][0]
    for b_ in arm.data.bones:
        d = b_.matrix_local - ra.data.bones[b_.name].matrix_local
        assert max(abs(x) for r in d for x in r) < 1e-4, ("reference rest differs", b_.name)
    act = ra.animation_data.action
    f0, f1 = (int(round(x)) for x in act.frame_range)
    rest = {pb.name: (Vector((0, 0, 0)), Quaternion(), Vector((1, 1, 1))) for pb in arm.pose.bones}
    S = []
    for f in range(f0, f1 + 1):
        sc.frame_set(f)
        P = dict(rest)
        for pb in ra.pose.bones:
            if pb.name in P:
                P[pb.name] = tuple(x.copy() for x in pb.matrix_basis.decompose())
        S.append(P)
    ra.animation_data.action = None
    for o in new:
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.actions.remove(act)
    need = []                               # our sole floor is 1 mm stricter than theirs: one lift, same for all frames
    for P in S:
        apply_pose(P)
        need.append(max(0.0, FLOOR_Z + 0.001 - min(float(foot_points(s_)[:, 2].min()) for s_ in "LR")))
    if max(need) > 0:
        S = lift_hips(S, np.full(len(S), max(need)))
    print(f"REFERENCE lifted {max(need) * 1000:.1f} mm onto the sole floor")
    _REF[path] = S
    print(f"REFERENCE {os.path.basename(path)}: {len(S)} frames ({f0}..{f1})")
    return S


def library_pose(name, culture="roman"):
    """0.45: a named pose of the library (cascadeur_lite/poses/<culture>/<name>.json, game space)
    on the rig, as {bone: (t, q, s)} of matrix_basis."""
    P = poses.load(culture, name)
    g = poses.globals_of(GBODY, poses.locals_of(GBODY, P))
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()
    by_idx = {GBODY.names[b_.name]: b_.name for b_ in arm.data.bones if b_.name in E_ALL}
    for i in GBODY.order:
        bn = by_idx.get(i)
        if bn is None:
            continue
        G = Matrix(np.asarray(g[i], float).tolist())
        t, q, _s = G.decompose()
        W = C4.inverted() @ Matrix.LocRotScale(t, q, None) @ E_ALL[bn].inverted()
        arm.pose.bones[bn].matrix = arm.matrix_world.inverted() @ W
        bpy.context.view_layer.update()
    return read_pose()


BASE_POSE = {n_: "reen_guard_k" for n_ in ("slash", "thrust", "impact", "bash", "guard")}
BASE_POSE["death"] = {"start": "reen_guard_k", "end": None}


def guard_first_frame():
    """Where every combat clip starts and ends: the library's reen_guard_k (0.45; it is frame 0 of
    Vladimir's reco_guard_ref/reen_guard_k.glb, taken over by the guard loop)."""
    global G0
    if G0 is None:
        G0 = library_pose("reen_guard_k")
    return G0


STILLS = [int(x) for x in ARGS[ARGS.index("--stills") + 1].split(",")] if "--stills" in ARGS else None
SHEET = "--sheet" in ARGS          # 0.45: PNG storyboard only, 8 frames x (3/4 front, side), no video
CHEST_Y = 1.25          # the opponent's chest (guard: Spine2 at 1.20 m, neck 1.38 m)
NO_EXPORT = "--no-export" in ARGS
REPORT = {}
os.makedirs(os.path.join(PACK, "previews"), exist_ok=True)
GUARD_GLB = os.path.join(PACK, "clips_glb", "guard.glb")
for name in CLIPS:
    if name not in BUILD:
        print("SKIP (not built yet):", name)
        continue
    g = dict(GAME[name])
    P0 = guard_first_frame() if name in STARTS_ON_GUARD else None
    doc, extra, shield_push = build_raw(name)
    a, b = doc["frame_range"]
    S = snapshot(a, b)
    contact = None
    if name == "guard":
        S = [dict(P) for P in ref_frames(REF_GUARD_GLB)]
        doc["loop"] = True
        doc["source"] = "reen_guard_k (reco_guard_ref, Vladimir 18 Dec)"
        prep = {"reference": "reen_guard_k", "frames": len(S)}
    if name in KEEP_MOTION:
        ph = doc.get("phases", {})
        hit = ph.get("contact")
        contact = None if hit is None else float((hit[0] if isinstance(hit, list) else hit) - a + 1)
        CUR_CLIP["name"] = name
        # 0.45 (their After 0.44 item 3): the game plays frames 3..contact in 0.5 s; the strike up to
        # the contact keeps its own timing, the tail after it is played faster into BASH_TAIL frames
        c0 = int(round(contact - 1))
        tail_src = len(S) - 1 - c0
        S = S[:c0 + 1] + [sample_S(S, c0 + tail_src * k / BASH_TAIL) for k in range(1, BASH_TAIL + 1)]
        _rm = lambda f: f if f - 1 <= c0 else 1 + c0 + (f - 1 - c0) * BASH_TAIL / tail_src
        doc["events"] = [dict(e, frame=round(_rm(e["frame"] - a + 1), 2)) for e in doc.get("events", [])]
        doc["phases"] = {k: ([round(_rm(x - a + 1), 1) for x in v] if isinstance(v, list) else round(_rm(v - a + 1), 1))
                         for k, v in ph.items()}
        doc["frame_range"] = [1, len(S)]
        a, b = 1, len(S)
        prep_tail = {"bash_tail_frames": [tail_src, BASH_TAIL]}
    elif g["kind"] == "strike":
        c_src = doc["phases"]["contact"]
        S, remap = warp_strike(S, c_src, doc["phases"]["back_to_guard"][1])
        contact = remap(c_src)
        doc["events"] = [dict(e, frame=round(remap(e["frame"]), 2)) for e in doc.get("events", [])]
        doc["loop"] = False
        doc["phases"] = {k: ([round(remap(x), 1) for x in v] if isinstance(v, list) else round(remap(v), 1))
                         for k, v in doc["phases"].items() if (v[0] if isinstance(v, list) else v) <= doc["phases"]["back_to_guard"][1]}
    if name == "impact":                    # 0.45: procedural knock-back from the library guard
        S = impact_knockback(P0)
        doc["frame_range"] = [1, len(S)]
        doc["events"] = [{"type": "hit", "frame": 2, "name": "hit"}]
        doc["phases"] = {"hit": 2, "back": [2, 10], "hold": [10, 13], "return": [13, 22]}
        doc["source"] = "procedural knock-back on reen_guard_k (0.45)"
        a, b = 1, len(S)
    if name == "death":
        S = death_fix(S)
        S = blend_ends(S, P0, n_in=6, start=True, end=False)
    if name in KEEP_MOTION:
        doc["loop"] = False                 # the 0.42 timing up to the contact; props seated by the game's rule
        S, prep = game_pass(name, doc, S)
        prep.update(prep_tail)
    elif name != "guard":
        S, prep = game_pass(name, doc, S)
    if name not in ("guard", "death"):
        S, nR = unflip_arm(S, "R")
        S, nL = unflip_arm(S, "L")
        prep["arm_unflipped_frames"] = [nL, nR]
        # what is left of a pop on the arms (a fast cut squeezed into ~10 frames) spread over the
        # frames around it: wrist/forearm under 27 deg a frame, the upper arm under 42
        _fw = ("RightForeArm", "RightHand_d", "LeftForeArm_d", "LeftForeArm", "LeftHand_d")
        S = depop(S, thresh=27.0, sigma=1.1, skip=tuple(b_ for b_ in S[0] if b_ not in _fw))
        S = depop(S, thresh=38.0, sigma=2.0, rounds=12, skip=tuple(b_ for b_ in S[0] if b_ not in ("RightArm", "LeftArm")))
    if name in COMBAT:
        S = blend_ends(S, P0, start=True, end=True)
        S = step_ends(S, wins=STEP_WINS[name])     # into and out of the guard: steps, not a slide
        S, prep["post_plant"] = plant_pass(S, cap=False, loop=False, lift=False)
    elif name in KEEP_MOTION:               # Vladimir 18 Dec: ends onto reen_guard_k, the strike and legs untouched
        S = blend_ends(S, P0, n_in=7, n_out=9, start=True, end=True)
        # the feet step (one, then the other) into and out of the guard, not slide; the bash keeps
        # both feet still over frames 1-12 and 45-62, so the steps use that time
        S = step_ends(S, wins=STEP_WINS["bash"])
        S, prep["post_plant"] = plant_pass(S, cap=False, loop=False, lift=False)
    if name == "run":                       # the faster heel-to-toe roll: no knee/ankle pop over 28 deg a frame
        _legs = set(LEG_B["L"] + LEG_B["R"]) | {"LeftToeBase", "RightToeBase"}
        _n = len(S) - 1                     # a closed loop (last frame == first): smooth it round
        _T = depop(S[:-1] * 3, thresh=28.0, skip=tuple(b_ for b_ in S[0] if b_ not in _legs))
        S = _T[_n:2 * _n] + [_T[_n]]
        S, prep["post_plant"] = plant_pass(S, cap=False, loop=False, lift=False)
    if name == "death":
        S = depop(shield_flat(S), skip=(M["hips"],))
    finish(name, doc, S)
    if name == "death":
        doc["sword_lifted_frames"] = keep_blade_above_floor(1, len(S))
        use_props("old")
        S = depop(snapshot(1, len(S)), thresh=18.0, skip=(M["hips"],))      # the hand's lifts, eased
        S, prep["post_lift_mm"] = post_floor(S, whole_body=True)
        finish(name, doc, S)
    n = len(S)
    seconds = (n - 1) / float(FPS)
    hit = next((e["frame"] for e in doc.get("events", []) if e.get("type") in ("impact", "hit")), None)
    release = None
    if contact is not None:
        release = round((contact - 1) / (n - 1), 4)
    elif hit is not None:
        release = round((hit - 1) / (n - 1), 4)
    move = float((doc.get("walk") or {}).get("speed_mps") or extra.get("speed_mps") or 0.0)
    summ, rows = audit(name, doc)
    summ["shield_hand_pushed_mm"] = shield_push
    summ["game_pass"] = prep
    print("AUDIT:", json.dumps(summ))
    rep = {"audit": summ}
    if not NO_EXPORT:
        doc_out = copy.deepcopy(doc)
        doc_out["vat_mode"] = "loop" if g["kind"] == "loop" else "once"
        doc_out["game"] = {"seconds": round(seconds, 4), "once": g["kind"] != "loop", "move": move,
                           "release": release, "label": g["label"], "name": "male/" + name,
                           "props": "scripts/props.gd ITEMS (gladius prop_01, scutum prop_02)"}
        doc_out["extra_bones"] = {sbones.SCAB_BONE: "at rest", sbones.HILT_BONE: "scale 1e-4 (the gladius is in the hand)"}
        with open(os.path.join(PACK, "clips_json", f"{name}.json"), "w", encoding="utf-8") as fh:
            json.dump(doc_out, fh, indent=1)
        glb, turned = export_clip(name)
        if name == "death":
            shutil.copy(glb, "/tmp/death_prefix.glb")      # the ragdoll's export, kept to re-run the fix on
        if name == "death":                 # their After 0.44 item 6: limits, arm out of the chest, scutum above the ground, start on reen_guard_k
            rep["fall_fix"] = fallfix.fix_fall(glb, GBODY, ("roman", "reen_guard_k"),
                                               {"gladius": GLADIUS_GLB, "scutum": SCUTUM_GLB})
            print("FALL FIX:", json.dumps(rep["fall_fix"], default=str))
        if os.environ.get("CL_STAGES"):
            shutil.copy(glb, f"/tmp/stage_{name}_0export.glb")
        if name in ("thrust", "slash"):     # their After 0.44 item 4, and his 18 Dec note: the point into the
            _p0 = poses.globals_of(GBODY, poses.locals_of(GBODY, poses.from_clip(GBODY, glb, 0)))  # opponent's
            _h0 = np.asarray(_p0[GBODY.names["Hips"]])[:3, 3]          # chest (1.25 m; 1.05 was the belly), to the
            _c0 = int(round(contact - 1))                                # right of the scutum's edge; hinge-elbow IK
            rep["thrust_aim"] = poses.aim_item(glb, GBODY, "gladius", GLADIUS_GLB, _c0,
                                               [_h0[0] - 0.12, CHEST_Y, _h0[2] + 1.55], cone=40, cone_step=20,
                                               n_out=3 if name == "slash" else 8)
            print("THRUST AIM:", json.dumps({k: rep["thrust_aim"][k] for k in ("tip_before", "tip_after")}))
            if name == "slash":             # the overhead stab: no follow-through down across the scutum to
                rep["retract"] = poses.retract_arm(glb, GBODY, "R", _c0, _c0 + 9, back=0.15, out_side=0.12)   # the
                print("RETRACT:", json.dumps({k: v["wrist_error_mm"] for k, v in rep["retract"]["frames"].items()}))  # ground
            if os.environ.get("CL_STAGES"):
                shutil.copy(glb, f"/tmp/stage_{name}_1aimed.glb")
        if name == "impact":                # the scutum takes the blow and stays where it was in front (it
            rep["shield_held"] = fallfix.hold_hand(glb, GBODY, "L", range(1, n - 1), ref=0)   # came into the face)
        if name not in ("guard", "death"):   # their After 0.44 items 1-2: props out of the skin, the arm swung at the shoulder
            _keep = {0, n - 1} if (name in GUARD_ENDS or g["kind"] == "loop") else ({0} if name in STARTS_ON_GUARD else set())
            rep["props_cleared"] = fallfix.clear_props(glb, GBODY, {"gladius": GLADIUS_GLB, "scutum": SCUTUM_GLB},
                                                       keep=_keep, max_deg=45)
            print("PROPS CLEARED:", name, json.dumps(rep["props_cleared"]))
            if os.environ.get("CL_STAGES"):
                shutil.copy(glb, f"/tmp/stage_{name}_2cleared.glb")
        if True:                            # their After 0.44 item 7: the wrist's twist into the forearm (guard too: its pose feeds the library)
            ends = {0, n - 1} if name in GUARD_ENDS else ({0} if name in STARTS_ON_GUARD else set())
            rep["twist_to_forearm"] = gp.twist_to_forearm(glb, GBODY, keep=ends, loop=(g["kind"] == "loop"))
            print("TWIST:", name, json.dumps(rep["twist_to_forearm"]))
        if name not in ("guard", "death"):   # a pop left by the passes above eased over the frames around
            _ends = {0, n - 1} if (name in GUARD_ENDS or g["kind"] == "loop") else ({0} if name in STARTS_ON_GUARD else set())
            rep["depop"] = [fallfix.depop_glb(glb, GBODY, keep=_ends)]
            for _r in range(3):             # the easing can put a prop back in the skin, or the blade on the
                _c = fallfix.clear_props(glb, GBODY, {"gladius": GLADIUS_GLB, "scutum": SCUTUM_GLB}, keep=_ends, max_deg=45)
                _b = fallfix.clear_board(glb, GBODY, GLADIUS_GLB, SCUTUM_GLB, keep=_ends)    # scutum: out again,
                rep.setdefault("board_cleared", []).append(_b)                              # eased again
                print("BOARD CLEARED:", name, json.dumps(_b))
                if not (_c.get("gladius") or _c.get("scutum") or _b["frames"]):
                    break
                rep["depop"].append(fallfix.depop_glb(glb, GBODY, keep=_ends))
            print("DEPOP:", name, json.dumps(rep["depop"]))
        gp.set_meta(glb, glb, name, seconds, g["kind"] != "loop", move=move, release=release, label=g["label"],
                    extra={"base_pose": BASE_POSE[name]} if name in BASE_POSE else None)
        gc = game_check(name, glb, sorted(set([1, n // 4, n // 2, 3 * n // 4, n])))
        gc["axes_fixed_deg"] = round(turned, 1)
        print("GAME CHECK:", json.dumps(gc))
        rep["game"] = gc
        acc = gp.check_clip(glb, BODY_GLB, g["kind"], props={"gladius": GLADIUS_GLB, "scutum": SCUTUM_GLB},
                            accept={"once_s_max": 0.8} if name == "impact" else None,
                            guard_glb=(GUARD_GLB if os.path.exists(GUARD_GLB) else GUARD_GLB[:-4] + ".FAILED.glb") if name in GUARD_ENDS else None, step=1,
                            contact=None if contact is None else (contact - 1) / (n - 1))
        print("ACCEPT:", name, "OK" if acc["ok"] else "FAIL", acc["fails"])
        rep["accept"] = acc
        if not acc["ok"]:          # 9.6: nothing broken reaches the pack unmarked
            os.replace(glb, glb[:-4] + ".FAILED.glb")
    if SHEET:
        a_, b_ = doc["frame_range"]
        _fin = os.path.join(PACK, "clips_glb", f"{name}.glb")
        _fin = _fin if os.path.exists(_fin) and (rep.get("accept") or {}).get("ok", True) else _fin[:-4] + ".FAILED.glb"
        if os.path.exists(_fin):
            rep["sheet_from"] = os.path.basename(_fin)
            print("SHEET FROM", _fin, load_final(_fin, a_), "frames")
        pick_ = sorted({int(round(a_ + i * (b_ - a_) / 7)) for i in range(8)})
        rep["sheet"] = make_sheet(name, render_clip(name, doc, frames=pick_, follow=(name == "death")),
                                  n_tiles=len(pick_), both=True)
    elif STILLS or RENDER:
        outs = render_clip(name, doc, frames=STILLS, follow=(name == "death"))
        rep["frames_dir"] = outs
        if RENDER and not STILLS:
            rep["sheet"] = make_sheet(name, outs)
    REPORT[name] = rep
    with open(os.path.join(PACK, "previews", f"{name}_check.json"), "w", encoding="utf-8") as fh:
        json.dump({"summary": rep, "frames": rows}, fh, indent=1, default=str)
if False:
    vids = [REPORT[n_]["video"] for n_ in ALL if n_ in REPORT and REPORT[n_].get("video")]
    lst = os.path.join("/tmp", "hastatus_frames", "all.txt")
    with open(lst, "w") as fh:
        fh.write("".join(f"file '{v}'\n" for v in vids))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                    os.path.join(OUT_PREV, "hastatus_combat_all.mp4")], check=True)
print("REPORT:", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "frames_dir"} for k, v in REPORT.items()}))
