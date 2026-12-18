"""Game rules of the Rome vs Carthage pack, and the acceptance check run on an exported clip.

Ported from the game repo (romevspunic, 18 Dec):
  - scripts/props.gd      where a hand prop sits: one rule for every clip (ITEMS, prop_xf);
  - scripts/joint_limits.gd  the joint limits VatBake clamps every frame to (Limits);
  - VatBake's skinning     body.glb rest x the clip's channels by node name (skin, globals).

check_clip() runs what the studio runs before a clip goes into the pack: feet never under the
floor (rest sole height), props by the game rule not through the body, joint limits, seam,
length, contact fraction, metadata. It returns the measures and the list of failures, so an
export can refuse or flag the clip. Pure numpy; the prop-through-body depth needs mathutils
(it runs inside Blender) and is skipped outside it.
"""
import json
import math
import re
import struct

import numpy as np

FPS = 30
FLOOR = -0.016          # rest-pose sole height of mh_roman_1 in body.glb space (metres, gltf Y)

# --------------------------------------------------------------------------- props.gd
HAND = (0.04, 0.08, 0.03)
ARM = (0.0, 0.12, -0.1)
AXES = {
    "BLADE_DOWN": ((0, 1, 0), (-1, 0, 0), (0, 0, 1)),     # gladius: hilt on top in the model
    "POINT_UP": ((0, 1, 0), (1, 0, 0), (0, 0, -1)),       # spears, falcata
    "UPRIGHT": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "SHIELD_HAND": ((1, 0, 0), (0, 0, -1), (0, 1, 0)),    # handle along socket X, face = socket Y, bottom = +Z
}
# the two the hastatus uses; load_items() reads the whole table from the game's props.gd
ITEMS = {
    "gladius": {"file": "prop_01_LOD0.glb", "socket": "RightHand", "len": 0.72, "grip": 0.83,
                "axes": AXES["BLADE_DOWN"], "at": HAND},
    "scutum": {"file": "prop_02_LOD0.glb", "socket": "LeftHand", "len": 1.1, "grip": 0.5,
               "axes": AXES["SHIELD_HAND"], "at": HAND, "shield": True},
}


def load_items(props_gd):
    """ITEMS of the game's scripts/props.gd as a dict (file, socket, len, grip, axes, at, thick,
    grip_x, tilt). Lines that do not parse are skipped."""
    src = open(props_gd, encoding="utf-8").read()
    consts = dict(AXES)
    consts.update({"HAND": HAND, "ARM": ARM})
    for m in re.finditer(r"const (\w+) := \[Vector3\(([^)]*)\), Vector3\(([^)]*)\), Vector3\(([^)]*)\)\]", src):
        consts[m.group(1)] = tuple(tuple(float(x) for x in g.split(",")) for g in m.groups()[1:])
    for m in re.finditer(r"const (\w+) := Vector3\(([^)]*)\)", src):
        consts[m.group(1)] = tuple(float(x) for x in m.group(2).split(","))
    out = {}
    body = src[src.index("const ITEMS"):]
    for m in re.finditer(r'^\s*"(\w+)": \{(.*)\},?\s*$', body, re.M):
        name, s = m.group(1), m.group(2)
        d = {}
        for k, v in re.findall(r'"(\w+)": ("[^"]*"|Vector3\([^)]*\)|[\w.\-]+)', s):
            if v.startswith('"'):
                d[k] = v.strip('"')
            elif v.startswith("Vector3"):
                d[k] = tuple(float(x) for x in v[8:-1].split(","))
            elif v in consts:
                d[k] = consts[v]
            elif v in ("true", "false"):
                d[k] = v == "true"
            else:
                try:
                    d[k] = float(v)
                except ValueError:
                    d[k] = v
        if "file" in d and "len" in d:
            out[name] = d
        if name == "rider":
            break
    return out


def _euler_yxz(deg):
    x, y, z = (math.radians(a) for a in deg)
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def prop_xf(item, aabb_min, aabb_max):
    """The prop's transform in its socket bone's axes (glTF), props.gd's mesh_for():
    xf = T(at) * (Basis(axes) * S(sv)) * T(-c). aabb: the model mesh's own box (gltf, Y up).
    Studio corrections (AnimFix.item_xf) are not included: the pack has none for gladius/scutum."""
    d = ITEMS[item] if isinstance(item, str) else item
    lo, hi = np.asarray(aabb_min, float), np.asarray(aabb_max, float)
    size = hi - lo
    h = max(size[1], 1e-3)
    sc = float(d["len"]) / h
    c = np.array([float(d.get("grip_x", lo[0] + 0.5 * size[0])), lo[1] + h * float(d["grip"]), lo[2] + 0.5 * size[2]])
    rot = np.column_stack([np.asarray(a, float) for a in d["axes"]])
    if "tilt" in d:
        rot = _euler_yxz(d["tilt"]) @ rot
    sr = sc
    if "thick" in d:
        sr = min(sc, float(d["thick"]) / max(size[0], size[2], 1e-4))
    m = np.eye(4)
    m[:3, :3] = rot @ np.diag([sr, sc, sr])
    m[:3, 3] = np.asarray(d["at"], float) - m[:3, :3] @ c
    return m


def model_points(glb):
    """Vertex positions of a prop model (first mesh, first primitive, as Props.mesh_for reads it)."""
    j, b = read_glb(glb)
    p = j["meshes"][0]["primitives"][0]
    pos = accessor(j, b, p["attributes"]["POSITION"]).astype(float)
    return pos


# --------------------------------------------------------------------------- glb io
_CT = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8, 5122: np.int16, 5120: np.int8}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def read_glb(path):
    b = open(path, "rb").read()
    if b[:4] != b"glTF":
        raise ValueError(f"{path}: not a GLB")
    jl = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20:20 + jl])
    o = 20 + jl
    if o + 8 > len(b):
        return j, bytearray()
    bl = struct.unpack("<I", b[o:o + 4])[0]
    return j, bytearray(b[o + 8:o + 8 + bl])


def write_glb(path, j, bin_):
    js = json.dumps(j, separators=(",", ":")).encode("utf-8")
    js += b" " * (-len(js) % 4)
    bn = bytes(bin_) + b"\0" * (-len(bin_) % 4)
    total = 12 + 8 + len(js) + 8 + len(bn)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<4sII", b"glTF", 2, total))
        fh.write(struct.pack("<I4s", len(js), b"JSON") + js)
        fh.write(struct.pack("<I4s", len(bn), b"BIN\0") + bn)


def accessor(j, b, i):
    a = j["accessors"][i]
    bv = j["bufferViews"][a["bufferView"]]
    dt = np.dtype(_CT[a["componentType"]])
    n = _NC[a["type"]]
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    st = bv.get("byteStride", dt.itemsize * n)
    raw = np.frombuffer(bytes(b), np.uint8)
    rows = [raw[off + k * st: off + k * st + dt.itemsize * n].view(dt) for k in range(a["count"])] \
        if st != dt.itemsize * n else None
    v = np.stack(rows) if rows is not None else \
        np.frombuffer(bytes(b), dt, count=a["count"] * n, offset=off).reshape(a["count"], n).copy()
    if a.get("normalized"):
        v = v.astype(np.float64) / np.iinfo(v.dtype).max
    return v


def quat_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_quat(R):
    t = np.trace(R)
    if t > 0:
        k = 0.5 / np.sqrt(t + 1.0)
        q = [(R[2, 1] - R[1, 2]) * k, (R[0, 2] - R[2, 0]) * k, (R[1, 0] - R[0, 1]) * k, 0.25 / k]
    else:
        i = int(np.argmax(np.diag(R)))
        j_, k_ = (i + 1) % 3, (i + 2) % 3
        r = np.sqrt(max(1.0 + R[i, i] - R[j_, j_] - R[k_, k_], 1e-12))
        q = [0.0, 0.0, 0.0, 0.0]
        q[i] = 0.5 * r
        q[j_] = (R[j_, i] + R[i, j_]) / (2 * r)
        q[k_] = (R[k_, i] + R[i, k_]) / (2 * r)
        q[3] = (R[k_, j_] - R[j_, k_]) / (2 * r)
    q = np.array(q)
    return q / np.linalg.norm(q)


def trs(t, r, s):
    m = np.eye(4)
    m[:3, :3] = quat_mat(r) * np.asarray(s, float)[None, :]
    m[:3, 3] = t
    return m


def _node_trs(n):
    return [np.array(n.get("translation", [0, 0, 0]), float), np.array(n.get("rotation", [0, 0, 0, 1]), float),
            np.array(n.get("scale", [1, 1, 1]), float)]


def _parents(j):
    p = {}
    for i, n in enumerate(j["nodes"]):
        for c in n.get("children", []):
            p[c] = i
    return p


def _names(j):
    return {n.get("name", ""): i for i, n in enumerate(j["nodes"])}


def _order(j, par):
    def depth(i):
        d = 0
        while i in par:
            i, d = par[i], d + 1
        return d
    return sorted(range(len(j["nodes"])), key=depth)


def _sample(times, vals, interp, path, t):
    if t <= times[0]:
        return vals[0]
    if t >= times[-1]:
        return vals[-1]
    k = int(np.searchsorted(times, t, side="right") - 1)
    if interp == "STEP":
        return vals[k]
    u = (t - times[k]) / (times[k + 1] - times[k])
    if path == "rotation":
        a, c = vals[k] / np.linalg.norm(vals[k]), vals[k + 1] / np.linalg.norm(vals[k + 1])
        d = float(a @ c)
        if d < 0:
            c, d = -c, -d
        if d > 0.9995:
            q = a + u * (c - a)
            return q / np.linalg.norm(q)
        th = np.arccos(d)
        return (np.sin((1 - u) * th) * a + np.sin(u * th) * c) / np.sin(th)
    return vals[k] * (1 - u) + vals[k + 1] * u


# --------------------------------------------------------------------------- a clip on the body
class Body:
    """body.glb as VatBake reads it: rest TRS, hierarchy, skin."""

    def __init__(self, body_glb):
        self.j, self.b = read_glb(body_glb)
        j, b = self.j, self.b
        self.names, self.par = _names(j), _parents(j)
        self.order = _order(j, self.par)
        self.base = [_node_trs(n) for n in j["nodes"]]
        self.mesh_node = next(i for i, n in enumerate(j["nodes"]) if "mesh" in n and "skin" in n)
        skin = j["skins"][j["nodes"][self.mesh_node]["skin"]]
        self.joints = skin["joints"]
        self.ibm = accessor(j, b, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        prim = j["meshes"][j["nodes"][self.mesh_node]["mesh"]]["primitives"][0]
        A = prim["attributes"]
        self.pos = accessor(j, b, A["POSITION"]).astype(float)
        self.jnt = accessor(j, b, A["JOINTS_0"]).astype(int)
        w = accessor(j, b, A["WEIGHTS_0"]).astype(float)
        self.w = w / np.maximum(w.sum(1, keepdims=True), 1e-8)
        self.tris = accessor(j, b, prim["indices"]).astype(int).reshape(-1, 3) if "indices" in prim else \
            np.arange(len(self.pos)).reshape(-1, 3)
        dom = self.jnt[np.arange(len(self.pos)), np.argmax(self.w, 1)]
        self.dominant = np.array([j["nodes"][self.joints[k]].get("name", "") for k in dom])
        self.rest_g = self.globals(None)

    def locals_at(self, clip, t):
        loc = [list(x) for x in self.base]
        if clip is not None:
            for node, path, tt, vv, interp in clip.chans:
                if node in self.names.values():
                    loc[node][{"translation": 0, "rotation": 1, "scale": 2}[path]] = _sample(tt, vv, interp, path, t)
        return loc

    def globals(self, clip, t=0.0):
        loc = self.locals_at(clip, t)
        g = [None] * len(self.j["nodes"])
        for i in self.order:
            m = trs(*loc[i])
            g[i] = g[self.par[i]] @ m if i in self.par else m
        return g

    def skin(self, g, mask=None):
        mats = np.stack([g[i] @ self.ibm[k] for k, i in enumerate(self.joints)])
        jn, w, pos = (self.jnt, self.w, self.pos) if mask is None else (self.jnt[mask], self.w[mask], self.pos[mask])
        M = np.einsum("vk,vkab->vab", w, mats[jn])
        return np.einsum("vab,vb->va", M[:, :3, :3], pos) + M[:, :3, 3]

    def descendants(self, name):
        root = self.names.get(name)
        out = set()
        if root is None:
            return out
        stack = [root]
        while stack:
            i = stack.pop()
            out.add(self.j["nodes"][i].get("name", ""))
            stack.extend(self.j["nodes"][i].get("children", []))
        return out


class Clip:
    """One animation of a clip GLB: channels mapped onto a Body's nodes by name."""

    def __init__(self, clip_glb, body, anim=None):
        self.j, self.b = read_glb(clip_glb)
        cj, cb = self.j, self.b
        an = cj["animations"][0] if anim is None else next(a for a in cj["animations"] if a.get("name") == anim)
        self.anim = an
        self.chans = []
        t_end = 0.0
        for ch in an["channels"]:
            nm = cj["nodes"][ch["target"]["node"]].get("name", "")
            if nm not in body.names or ch["target"]["path"] == "weights":
                continue
            s = an["samplers"][ch["sampler"]]
            tt = accessor(cj, cb, s["input"])[:, 0].astype(float)
            self.chans.append((body.names[nm], ch["target"]["path"], tt, accessor(cj, cb, s["output"]).astype(float),
                               s.get("interpolation", "LINEAR")))
            t_end = max(t_end, float(tt[-1]))
        self.seconds = t_end
        self.n_frames = int(round(t_end * FPS)) + 1
        self.extras = an.get("extras", {})
        self.name = an.get("name", "")

    def times(self, step=1):
        return [k / FPS for k in range(0, self.n_frames, step)]


# --------------------------------------------------------------------------- joint_limits.gd
LIMIT_TABLE = [
    ("LeftUpLeg", "LeftLeg", "down", "front", "out", 120, 20, 45, 30, 45),
    ("RightUpLeg", "RightLeg", "down", "front", "out", 120, 20, 45, 30, 45),
    ("LeftLeg", "LeftFoot", "parent", "back", "out", 140, 3, 6, 6, 12),
    ("RightLeg", "RightFoot", "parent", "back", "out", 140, 3, 6, 6, 12),
    ("LeftFoot", "LeftToeBase", "rest", "up", "out", 20, 50, 15, 20, 30),
    ("RightFoot", "RightToeBase", "rest", "up", "out", 20, 50, 15, 20, 30),
    ("LeftShoulder", "LeftArm", "rest", "up", "front", 25, 10, 15, 15, 25),
    ("RightShoulder", "RightArm", "rest", "up", "front", 25, 10, 15, 15, 25),
    ("LeftArm", "LeftForeArm_d", "down", "front", "out", 180, 60, 180, 30, 80),
    ("RightArm", "RightForeArm", "down", "front", "out", 180, 60, 180, 30, 80),
    ("LeftForeArm_d", "LeftHand_d", "parent", "front", "out", 150, 3, 10, 10, 90),
    ("RightForeArm", "RightHand_d", "parent", "front", "out", 150, 3, 10, 10, 90),
    ("LeftHand_d", "mixamorig:LeftHandMiddle1", "parent", "front", "out", 75, 70, 30, 30, 20),
    ("RightHand_d", "mixamorig:RightHandMiddle1", "parent", "front", "out", 75, 70, 30, 30, 20),
    ("Spine", "Spine1", "up", "front", "left", 30, 12, 12, 12, 12),
    ("Spine1", "Spine2", "up", "front", "left", 30, 10, 10, 10, 10),
    ("Spine2", "Neck", "up", "front", "left", 30, 8, 8, 8, 8),
    ("Neck", "Head_d", "up", "front", "left", 25, 25, 25, 25, 40),
    ("Head_d", "", "up", "front", "left", 25, 25, 25, 25, 40),
]


def _n(v):
    v = np.asarray(v, float)
    L = np.linalg.norm(v)
    return v / L if L > 1e-12 else v


def _ortho(R):
    U, _s, Vt = np.linalg.svd(R)
    return U @ Vt


def q_mul(a, b):
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])


def q_inv(q):
    return np.array([-q[0], -q[1], -q[2], q[3]]) / float(np.dot(q, q))


def q_axis(axis, ang):
    s = math.sin(ang / 2)
    a = _n(axis)
    return np.array([a[0] * s, a[1] * s, a[2] * s, math.cos(ang / 2)])


def q_rot(q, v):
    return quat_mat(q) @ np.asarray(v, float)


def _arc(a, b):
    c = np.cross(a, b)
    dt = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if np.linalg.norm(c) < 1e-7:
        if dt > 0.0:
            return np.array([0.0, 0.0, 0.0, 1.0])
        perp = _n(np.cross(a, (1, 0, 0) if abs(a[0]) < 0.9 else (0, 1, 0)))
        return q_axis(perp, math.pi)
    return q_axis(c, math.atan2(np.linalg.norm(c), dt))


class Limits:
    """JointLimits.setup() on a Body: angles(), excess(), clamp_q() of joint_limits.gd."""

    def __init__(self, body):
        self.J = {}
        UP, DOWN = np.array([0.0, 1, 0]), np.array([0.0, -1, 0])
        for bn, cn, neutral, fdir, odir, *lim in LIMIT_TABLE:
            if bn not in body.names:
                continue
            bi = body.names[bn]
            if bi not in body.par:
                continue
            pi = body.par[bi]
            pb = _ortho(body.rest_g[pi][:3, :3])
            own = _ortho(body.rest_g[bi][:3, :3])
            q_rest = _n(body.base[bi][1])
            side = 1.0 if bn.startswith("Left") else (-1.0 if bn.startswith("Right") else 1.0)
            to_par = lambda v: _n(pb.T @ np.asarray(v, float))
            c = np.zeros(3)
            if cn and cn in body.names and body.par.get(body.names[cn]) == bi:
                c = _n(body.base[body.names[cn]][0])
            elif cn and cn in body.names:
                c = _n(own.T @ (body.rest_g[body.names[cn]][:3, 3] - body.rest_g[bi][:3, 3]))
            if np.linalg.norm(c) < 0.5:
                c = _n(own.T @ UP)
            if neutral == "down":
                n0 = to_par(DOWN)
            elif neutral == "up":
                n0 = to_par(UP)
            elif neutral == "parent":
                n0 = _n(body.base[bi][0])
            else:
                n0 = _n(q_rot(q_rest, c))
            dirs = {"front": (0, 0, 1), "back": (0, 0, -1), "up": (0, 1, 0), "out": (side, 0, 0), "left": (1, 0, 0)}
            f = to_par(dirs[fdir])
            f = _n(f - n0 * f.dot(n0))
            o = to_par(dirs[odir])
            o = _n(o - n0 * o.dot(n0) - f * o.dot(f))
            self.J[bn] = {"n0": n0, "f": f, "o": o, "c": c, "rest": q_rest, "lim": [float(x) for x in lim]}

    def _proj(self, J, d):
        fl = math.atan2(d.dot(J["f"]), d.dot(J["n0"]))
        L = J["lim"]
        lo, hi = -math.radians(L[1]), math.radians(L[0])
        best, bd = fl, math.inf
        for c in (fl, fl + 2 * math.pi, fl - 2 * math.pi):
            dd = max(0.0, max(lo - c, c - hi))
            if dd < bd - 1e-6:
                bd, best = dd, c
        return best, math.asin(float(np.clip(d.dot(J["o"]), -1, 1)))

    def _twist(self, J, q, d):
        d_rest = _n(q_rot(J["rest"], J["c"]))
        ref = q_mul(_arc(d_rest, d), J["rest"])
        r = _n(q_mul(q, q_inv(ref)))
        a = 2.0 * math.atan2(float(np.dot(r[:3], d)), r[3])
        return (a + math.pi) % (2 * math.pi) - math.pi

    def angles(self, bone, q):
        """(flex(+)/extension(-), abduction(+)/adduction(-), twist) in degrees for the local rotation q (xyzw)."""
        J = self.J[bone]
        q = _n(q)
        d = _n(q_rot(q, J["c"]))
        fl, ab = self._proj(J, d)
        return math.degrees(fl), math.degrees(ab), math.degrees(self._twist(J, q, d))

    def _unproj(self, J, fl, ab):
        return _n(J["n0"] * (math.cos(ab) * math.cos(fl)) + J["f"] * (math.cos(ab) * math.sin(fl)) +
                  J["o"] * math.sin(ab))

    def clamp(self, bone, q, margin=0.0):
        """clamp_q() without the clip's own range: the local rotation q pulled inside the limits
        (each of flex, abduction, twist on its own), `margin` degrees inside them."""
        J = self.J[bone]
        L = [max(0.0, x - margin) for x in J["lim"]]
        q = _n(q)
        d = _n(q_rot(q, J["c"]))
        fl, ab = self._proj(J, d)
        fl2 = min(max(fl, -math.radians(L[1])), math.radians(L[0]))
        ab2 = min(max(ab, -math.radians(L[3])), math.radians(L[2]))
        tw = self._twist(J, q, d)
        tm = math.radians(L[4])
        if abs(fl2 - fl) < 1e-6 and abs(ab2 - ab) < 1e-6 and -tm - 1e-6 <= tw <= tm + 1e-6:
            return q
        d2 = self._unproj(J, fl2, ab2)
        d_rest = _n(q_rot(J["rest"], J["c"]))
        return _n(q_mul(q_mul(q_axis(d2, min(max(tw, -tm), tm)), _arc(d_rest, d2)), J["rest"]))

    def excess(self, bone, q):
        a = self.angles(bone, q)
        L = self.J[bone]["lim"]
        return max(a[0] - L[0], -a[0] - L[1], a[1] - L[2], -a[1] - L[3], abs(a[2]) - L[4], 0.0)


# --------------------------------------------------------------------------- metadata
def set_meta(glb_in, glb_out, clip_id, seconds, once, move=0.0, release=None, label="", prefix="male", extra=None):
    """Name the (single) animation prefix/clip_id and put the game's extras on it."""
    j, b = read_glb(glb_in)
    if len(j.get("animations", [])) != 1:
        raise ValueError(f"{glb_in}: {len(j.get('animations', []))} animations, expected one")
    an = j["animations"][0]
    an["name"] = f"{prefix}/{clip_id}"
    ex = {"seconds": round(float(seconds), 4), "once": bool(once), "move": round(float(move), 3),
          "release": None if release is None else round(float(release), 4), "label": label, "fps": FPS}
    if extra:
        ex.update(extra)
    an["extras"] = ex
    write_glb(glb_out, j, b)
    return ex


# --------------------------------------------------------------------------- the acceptance check
ACCEPT = {"lint_max": 15, "floor_tol": 0.001, "prop_depth": 0.015, "seam": 0.001, "death_s": 3.0,
          "strike_s": (0.95, 1.2), "release": (0.28, 0.36), "limit_tol": 1.0, "pop_deg": 30.0,
          "pop_deg_body": 45.0, "float_tol": 0.02}       # wrists/forearms (where pops show on a held prop) vs the rest
CHECK_VERSION = 1


def _foot_mask(body):
    feet = set()
    for s in ("Left", "Right"):
        feet |= body.descendants(s + "Foot")
    return np.isin(body.dominant, sorted(feet))


# body capsules for the prop-through-body measure: (bone, child joint); the radius is the median
# distance of the bone's own skin to the segment in the rest pose (a capsule inside the skin, so a
# prop "in the body" is really in it, not grazing cloth)
CAPSULES = [("Hips", "Spine"), ("Spine", "Spine1"), ("Spine1", "Spine2"), ("Spine2", "Neck"), ("Neck", "Head_d"),
            ("LeftUpLeg", "LeftLeg"), ("LeftLeg", "LeftFoot"), ("RightUpLeg", "RightLeg"), ("RightLeg", "RightFoot"),
            ("LeftArm", "LeftForeArm_d"), ("LeftForeArm_d", "LeftHand_d"), ("RightArm", "RightForeArm"),
            ("RightForeArm", "RightHand_d")]


def _seg_dist(P, a, b):
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    return np.linalg.norm(P - (a + t[:, None] * ab[None, :]), axis=1)


def capsules(body):
    """[(bone, child, radius)] of the body in its rest pose."""
    V = body.skin(body.rest_g)
    out = []
    for bn, cn in CAPSULES:
        if bn not in body.names or cn not in body.names:
            continue
        a, b = body.rest_g[body.names[bn]][:3, 3], body.rest_g[body.names[cn]][:3, 3]
        m = body.dominant == bn
        if bn == "Spine2":                      # the chest: not the arms' armour that rides on it
            m &= np.abs(V[:, 0]) < 0.17
        if m.sum() < 20:
            continue
        out.append((bn, cn, float(np.median(_seg_dist(V[m], a, b)))))
    head = body.names.get("Head_d")
    if head is not None:
        m = body.dominant == "Head_d"
        a = body.rest_g[head][:3, 3]
        b = a + np.array([0.0, 0.18, 0.0])
        out.append(("Head_d", "", float(np.median(_seg_dist(V[m], a, b)))))
    return out


def prop_depth(body, caps, g, P, skip=()):
    """Deepest point of P inside the body capsules on globals g (metres) and the bone it is in."""
    best, where = 0.0, None
    for bn, cn, r in caps:
        if bn in skip:
            continue
        a = g[body.names[bn]][:3, 3]
        b = g[body.names[cn]][:3, 3] if cn else a + g[body.names[bn]][:3, :3] @ np.array([0.0, 0.18, 0.0])
        d = r - float(_seg_dist(P, a, b).min())
        if d > best:
            best, where = d, bn
    return best, where


def check_clip(clip_glb, body_glb, kind, props=None, guard_glb=None, step=1, accept=None, contact=None):
    """The pack's acceptance check on one exported clip.
    kind: "loop" (idle, guard, run), "strike" (once, ~1 s, contact at 30-33 %), "once" (impact...),
    "death". props: {item: model_glb} seated by the game rule. guard_glb: the clip whose first frame
    every combat clip starts and ends on. Returns {"ok", "fails", ...measures}."""
    A = dict(ACCEPT)
    A.update(accept or {})
    body = Body(body_glb)
    clip = Clip(clip_glb, body)
    lim = Limits(body)
    rep = {"seconds": round(clip.seconds, 4), "frames": clip.n_frames, "name": clip.name, "extras": clip.extras}
    fails = []
    times = clip.times(step)
    if clip.times()[-1] not in times:
        times.append(clip.times()[-1])
    foot = _foot_mask(body)
    rest_sole = float(body.skin(body.rest_g, foot)[:, 1].min())
    rep["rest_sole_m"] = round(rest_sole, 4)
    floor = min(FLOOR, rest_sole) if kind != "death" else FLOOR
    lows, body_low = [], []
    over = {}
    prop_xfs = {}
    for item, model in (props or {}).items():
        pts = model_points(model)
        prop_xfs[item] = (prop_xf(item, pts.min(0), pts.max(0)), pts[::max(1, len(pts) // 600)])
    depth = {k: [] for k in prop_xfs}
    caps = capsules(body)
    first = last = None
    jump = {}
    prev_loc = None
    for t in clip.times():
        loc = body.locals_at(clip, t)
        if prev_loc is not None:
            for bn in lim.J:
                i = body.names[bn]
                a, b = _n(prev_loc[i][1]), _n(loc[i][1])
                ang = math.degrees(2 * math.acos(min(1.0, abs(float(a @ b)))))
                jump[bn] = max(jump.get(bn, 0.0), ang)
        prev_loc = loc
    rep["max_jump_deg"] = {k: round(v, 1) for k, v in sorted(jump.items(), key=lambda kv: -kv[1])[:4]}
    _lim = lambda k: A["pop_deg"] if ("Hand" in k or "ForeArm" in k) else A["pop_deg_body"]
    pops = {k: round(v, 1) for k, v in jump.items() if v > _lim(k)}
    if pops:
        fails.append(f"joint pops per frame (over {A['pop_deg']:.0f} deg wrist/forearm, {A['pop_deg_body']:.0f} other): {pops}")
    for k_t, t in enumerate(times):
        g = clip and body.globals(clip, t)
        V = body.skin(g)
        if first is None:
            first = V
        last = V
        lows.append(float(V[foot, 1].min()))
        body_low.append(float(V[:, 1].min()))
        loc = body.locals_at(clip, t)
        for bn in lim.J:
            e = lim.excess(bn, loc[body.names[bn]][1])
            if e > A["limit_tol"]:
                over.setdefault(bn, []).append((k_t, e))
        if kind != "death":
            for item, (xf, pts) in prop_xfs.items():
                sock = ITEMS[item]["socket"]
                G = g[body.names[sock]] @ xf
                P = pts @ G[:3, :3].T + G[:3, 3]
                dp, where = prop_depth(body, caps, g, P)
                depth[item].append((dp, where))
    rep["feet_min_m"] = round(min(lows), 4)
    rep["floor_m"] = round(floor, 4)
    rep["body_min_m"] = round(min(body_low), 4)
    if min(lows) < floor - A["floor_tol"]:
        bad = sum(1 for x in lows if x < floor - A["floor_tol"])
        fails.append(f"feet under the floor by {1000 * (floor - min(lows)):.1f} mm ({bad} of {len(lows)} frames)")
    # 0.44: a clip that stands in place (not a run, not a death) keeps a foot on the ground: no
    # frame where both soles hang over it (a whole-body lift used to float the guard 5-8 cm)
    if kind != "death" and not (clip.extras or {}).get("move") and A.get("float_tol") is not None:
        hang = [x - floor for x in lows]
        bad = sum(1 for x in hang if x > A["float_tol"])
        rep["feet_hang_max_m"] = round(max(hang), 4)
        if bad:
            fails.append(f"both feet off the ground by up to {1000 * max(hang):.0f} mm ({bad} of {len(lows)} frames)")
    if kind == "death" and min(body_low) < floor - 0.01:
        fails.append(f"body under the floor by {1000 * (floor - min(body_low)):.0f} mm")
    rep["joints_over"] = {k: {"frames": len(v), "worst_deg": round(max(e for _, e in v), 1)} for k, v in over.items()}
    # one warning per bone per run of frames over its limit (how a lint reports a held bad pose)
    runs = 0
    for v in over.values():
        ks = sorted(k for k, _ in v)
        runs += 1 + sum(1 for a_, b_ in zip(ks, ks[1:]) if b_ != a_ + 1)
    rep["lint_proxy"] = {"bones": len(over), "warnings": runs, "bone_frames": sum(len(v) for v in over.values())}
    if runs > A["lint_max"]:
        fails.append(f"joint limits: {runs} warnings ({len(over)} bones over)")
    for item, ds in depth.items():
        if ds:
            worst = max(d for d, _ in ds)
            rep[f"{item}_in_body_mm"] = round(1000 * worst, 1)
            rep[f"{item}_in_body_frames"] = sum(1 for d, _ in ds if d > A["prop_depth"])
            rep[f"{item}_in_body_where"] = sorted({w for d, w in ds if d > A["prop_depth"]})
            if worst > A["prop_depth"]:
                fails.append(f"{item} {1000 * worst:.0f} mm into the body ({rep[f'{item}_in_body_frames']} frames)")
    if kind == "loop":
        seam = float(np.linalg.norm(first - last, axis=1).max())
        rep["seam_mm"] = round(1000 * seam, 2)
        if seam > A["seam"]:
            fails.append(f"loop seam {1000 * seam:.1f} mm")
    if guard_glb and kind in ("strike", "once"):
        gclip = Clip(guard_glb, body)
        G0 = body.skin(body.globals(gclip, 0.0))
        s0 = float(np.linalg.norm(first - G0, axis=1).max())
        s1 = float(np.linalg.norm(last - G0, axis=1).max())
        rep["seam_guard_mm"] = [round(1000 * s0, 2), round(1000 * s1, 2)]
        if max(s0, s1) > A["seam"]:
            fails.append(f"start/end off the guard pose by {1000 * max(s0, s1):.1f} mm")
    if kind == "death" and clip.seconds > A["death_s"] + 1e-6:
        fails.append(f"death {clip.seconds:.2f} s > {A['death_s']} s")
    if kind == "strike":
        lo, hi = A["strike_s"]
        if not lo <= clip.seconds <= hi:
            fails.append(f"strike {clip.seconds:.2f} s, expected {lo}-{hi} s")
        rel = clip.extras.get("release") if contact is None else contact
        if rel is None or not A["release"][0] <= rel <= A["release"][1]:
            fails.append(f"contact at {rel}, expected {A['release'][0]}-{A['release'][1]} of the clip")
    for k in ("seconds", "once", "move", "release", "label"):
        if k not in clip.extras:
            fails.append(f"extras: no {k}")
    if not clip.name.startswith(("male/", "female/")):
        fails.append(f"animation name {clip.name!r} is not <gender>/<clip_id>")
    rep["fails"] = fails
    rep["ok"] = not fails
    return rep
