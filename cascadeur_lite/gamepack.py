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


def _aspis_arm(tilt_deg=10.0):
    """0.52: the aspis (hoplon) on the forearm, not in the fist: the forearm through the porpax at
    the centre, the fist on the antilabe near the rim. LeftForeArm's axes (Mixamo): Y along the bone
    (elbow to wrist), -X the thumb side, -Z the back of the forearm (measured on body.glb's hand:
    thumb and knuckles). The board's face (model Z) looks out over the back of the forearm, its up
    (model Y) to the thumb side, its across (model X) along the bone; tilted `tilt_deg` about the
    thumb axis so the fist end of the forearm lies nearer the rim plane than the elbow end (the dish
    is deep at the centre, shallow at the rim)."""
    t = math.radians(tilt_deg)
    cz = (0.0, -math.sin(t), -math.cos(t))      # face out: the back of the forearm, leaning to the elbow
    cy = (-1.0, 0.0, 0.0)                       # up: the thumb side
    cx = tuple(float(v) for v in np.cross(cy, cz))
    return tuple(tuple(round(v, 4) for v in a) for a in (cx, cy, cz))


AXES["ASPIS_ARM"] = _aspis_arm()
# where the aspis sits on the forearm (0.52): its centre 3 cm past the elbow, the forearm's axis 4.5 cm
# deep in the dish; `at` is the model's box centre (half the dish depth, 11 cm) in the bone's axes
ASPIS_AT = (0.0, 0.03, -0.004)
# the two the hastatus uses; load_items() reads the whole table from the game's props.gd
ITEMS = {
    "gladius": {"file": "prop_01_LOD0.glb", "socket": "RightHand", "len": 0.72, "grip": 0.83,
                "axes": AXES["BLADE_DOWN"], "at": HAND},
    "scutum": {"file": "prop_02_LOD0.glb", "socket": "LeftHand", "len": 1.1, "grip": 0.5,
               "axes": AXES["SHIELD_HAND"], "at": HAND, "shield": True},
    # 0.48: the heavy pilum (the pack's own model, props/prop_pilum_heavy.glb), thrown from the right
    # fist; the second one held upright in the shield fist behind the scutum, parallel to its handle's
    # upright (the scutum's axes), 2 cm nearer the palm than the handle
    "pilum": {"file": "prop_pilum_heavy.glb", "socket": "RightHand", "slot": "throw", "len": 2.0, "grip": 0.42,
              "axes": AXES["POINT_UP"], "at": HAND},
    "pilum_spare": {"file": "prop_pilum_heavy.glb", "socket": "LeftHand", "slot": "spare", "len": 2.0, "grip": 0.36,
                    "axes": AXES["SHIELD_HAND"], "at": (0.04, 0.06, 0.03)},
    # 0.52 other cultures: as in the game's props.gd (11-17 Dec), plus "aspis" (new: on the forearm)
    "spear": {"file": "prop_04_LOD0.glb", "socket": "RightHand", "slot": "main", "len": 2.4, "thick": 0.07,
              "grip": 0.35, "axes": AXES["POINT_UP"], "at": HAND},
    "longsword": {"file": "tool_longsword_gaul.glb", "socket": "RightHand", "slot": "main", "len": 0.97, "grip": 0.1,
                  "axes": AXES["POINT_UP"], "at": HAND},
    "falcata": {"file": "prop_07_LOD0.glb", "socket": "RightHand", "slot": "main", "len": 0.65, "grip": 0.12,
                "axes": AXES["POINT_UP"], "at": HAND},
    "knife": {"file": "tool_knife.glb", "socket": "RightHand", "slot": "melee", "len": 0.26, "grip": 0.2,
              "axes": AXES["POINT_UP"], "at": HAND},
    "sling": {"file": "tool_sling.glb", "socket": "RightHand", "slot": "main", "len": 0.52, "grip": 0.97,
              "axes": AXES["BLADE_DOWN"], "at": HAND},
    "bow": {"file": "tool_bow.glb", "socket": "LeftHand", "slot": "off", "len": 1.15, "grip": 0.5, "grip_x": -0.15,
            "axes": AXES["POINT_UP"], "at": HAND,
            # the game's data/anim_fix.json items.bow (studio seat of the bow, AnimFix.item_xf)
            "fix": {"pos": (-0.06, -0.024, -0.007), "rot": (-0.7, 1.4, 167.8), "scale": 1.0}},
    "pugio": {"file": "tool_pugio.glb", "socket": "RightHand", "slot": "melee", "len": 0.3, "grip": 0.2,
              "axes": AXES["POINT_UP"], "at": HAND},
    "thureos": {"file": "shield_gaul.glb", "socket": "LeftHand", "slot": "off", "len": 1.15, "grip": 0.5,
                "axes": AXES["SHIELD_HAND"], "at": HAND, "shield": True},
    "iber_scutum": {"file": "shield_iberian.glb", "socket": "LeftHand", "slot": "off", "len": 1.0, "grip": 0.5,
                    "axes": AXES["SHIELD_HAND"], "at": HAND, "shield": True},
    "hoplon": {"file": "prop_08_LOD0.glb", "socket": "LeftHand", "slot": "off", "len": 0.95, "grip": 0.5,
               "axes": AXES["SHIELD_HAND"], "at": HAND, "shield": True},
    "aspis": {"file": "prop_08_LOD0.glb", "socket": "LeftForeArm", "slot": "off", "len": 0.9, "grip": 0.5,
              "axes": AXES["ASPIS_ARM"], "at": ASPIS_AT, "shield": True},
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
    An item's "fix" is the game's studio correction (data/anim_fix.json items, AnimFix.item_xf):
    xf = T(at) * fix * (Basis(axes) * S(sv)) * T(-c), fix = T(pos) * (Rx Ry Rz) * scale."""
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
    fp = np.zeros(3)
    if "fix" in d:
        f = d["fix"]
        rx, ry, rz = (math.radians(a) for a in f.get("rot", (0, 0, 0)))
        Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
        Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
        Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
        m[:3, :3] = (Rx @ Ry @ Rz) * float(f.get("scale", 1.0)) @ m[:3, :3]
        fp = np.asarray(f.get("pos", (0, 0, 0)), float)
    m[:3, 3] = np.asarray(d["at"], float) + fp - m[:3, :3] @ c
    return m


def model_points(glb):
    """Vertex positions of a prop model (first mesh, first primitive, as Props.mesh_for reads it)."""
    j, b = read_glb(glb)
    p = j["meshes"][0]["primitives"][0]
    pos = accessor(j, b, p["attributes"]["POSITION"]).astype(float)
    return pos


def model_mesh(glb):
    """Vertices and triangles of a prop model (first mesh, first primitive)."""
    j, b = read_glb(glb)
    p = j["meshes"][0]["primitives"][0]
    pos = accessor(j, b, p["attributes"]["POSITION"]).astype(float)
    return pos, accessor(j, b, p["indices"]).astype(int).reshape(-1, 3)


class Board:
    """0.45: the scutum as a surface, for the sword-against-shield check. A low-poly board has few
    vertices, so a blade or an arm can pass between them; this samples the triangles about every
    cm and keeps, per 2 cm cell of the board's face (model x, y), the height of its front (model z)."""

    def __init__(self, glb, step=0.01, cell=0.02, seed=0):
        V, T = model_mesh(glb)
        A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
        ar = np.linalg.norm(np.cross(B - A, C - A), axis=1) / 2
        n = np.maximum(1, (ar / step ** 2).astype(int))
        idx = np.repeat(np.arange(len(T)), n)
        rng = np.random.default_rng(seed)
        u, v = rng.random(len(idx)), rng.random(len(idx))
        m = u + v > 1
        u[m], v[m] = 1 - u[m], 1 - v[m]
        self.P = A[idx] + u[:, None] * (B[idx] - A[idx]) + v[:, None] * (C[idx] - A[idx])
        self.cell = cell
        self.lo = self.P[:, :2].min(0)
        ij = np.floor((self.P[:, :2] - self.lo) / cell).astype(int)
        self.shape = tuple(ij.max(0) + 1)
        self.front = np.full(self.shape, -np.inf)
        np.maximum.at(self.front, (ij[:, 0], ij[:, 1]), self.P[:, 2])
        self.inside = np.isfinite(self.front)

    def gap(self, G, a, b):
        """Closest distance (m) of segment a-b (world) to the board seated by G."""
        W = self.P @ G[:3, :3].T + G[:3, 3]
        d = b - a
        t = np.clip(((W - a) @ d) / max(float(d @ d), 1e-12), 0, 1)
        return float(np.linalg.norm(W - (a + t[:, None] * d), axis=1).min())

    def over(self, G, pts):
        """How many of pts (world) hang in front of the board's face, inside its outline."""
        Gi = np.linalg.inv(G)
        L = pts @ Gi[:3, :3].T + Gi[:3, 3]
        ij = np.floor((L[:, :2] - self.lo) / self.cell).astype(int)
        ok = (ij >= 0).all(1) & (ij[:, 0] < self.shape[0]) & (ij[:, 1] < self.shape[1])
        hit = np.zeros(len(L), bool)
        k = np.where(ok)[0]
        f = self.front[ij[k, 0], ij[k, 1]]
        hit[k] = self.inside[ij[k, 0], ij[k, 1]] & (L[k, 2] > f)
        return int(hit.sum())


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


def write_clip(template_glb, out_glb, frames, body, name="clip"):
    """0.46: a clip GLB written from per-frame body locals (list over frames of [t, q, s] per node),
    30 fps, one animation. The template (any clip GLB of the pack: nodes, skin, inverse binds) gives
    the skeleton; every node under the hips and the skin's joints gets translation / rotation / scale
    keys on every frame. The template's own animations are dropped."""
    j, b = read_glb(template_glb)
    tn = {n.get("name", ""): i for i, n in enumerate(j["nodes"])}
    keep_acc = set()
    for sk in j.get("skins", []):
        if "inverseBindMatrices" in sk:
            keep_acc.add(sk["inverseBindMatrices"])
    nj = {k: v for k, v in j.items() if k not in ("animations", "accessors", "bufferViews", "buffers")}
    acc, bvs, blob = [], [], bytearray()

    def put(arr, typ, comp=5126, minmax=False, target=None):
        arr = np.ascontiguousarray(arr, dtype=np.float32 if comp == 5126 else _CT[comp])
        while len(blob) % 4:
            blob.append(0)
        bv = {"buffer": 0, "byteOffset": len(blob), "byteLength": arr.nbytes}
        blob.extend(arr.tobytes())
        bvs.append(bv)
        a = {"bufferView": len(bvs) - 1, "componentType": comp, "count": int(arr.shape[0]), "type": typ}
        if minmax:
            a["min"] = [float(x) for x in np.atleast_1d(arr.min(0))]
            a["max"] = [float(x) for x in np.atleast_1d(arr.max(0))]
        acc.append(a)
        return len(acc) - 1

    remap = {}
    for i in sorted(keep_acc):
        a = j["accessors"][i]
        remap[i] = put(accessor(j, b, i).reshape(a["count"], -1), a["type"], a["componentType"])
    for sk in nj.get("skins", []):
        if "inverseBindMatrices" in sk:
            sk["inverseBindMatrices"] = remap[sk["inverseBindMatrices"]]
    frames = rest_sockets(frames, body, j)
    n = len(frames)
    tacc = put(np.arange(n, dtype=float).reshape(-1, 1) / FPS, "SCALAR", minmax=True)
    names = sorted(set(joints_names(body)) & set(tn))
    samplers, channels = [], []
    for nm in names:
        i = body.names[nm]
        T = np.array([f[i][0] for f in frames], float)
        Q = np.array([_n(np.asarray(f[i][1], float)) for f in frames], float)
        for k in range(1, n):
            if Q[k] @ Q[k - 1] < 0:
                Q[k] = -Q[k]
        S = np.array([f[i][2] for f in frames], float)
        for path, arr, typ in (("translation", T, "VEC3"), ("rotation", Q, "VEC4"), ("scale", S, "VEC3")):
            samplers.append({"input": tacc, "output": put(arr, typ), "interpolation": "LINEAR"})
            channels.append({"sampler": len(samplers) - 1, "target": {"node": tn[nm], "path": path}})
    nj["animations"] = [{"name": name, "samplers": samplers, "channels": channels}]
    nj["accessors"], nj["bufferViews"] = acc, bvs
    nj["buffers"] = [{"byteLength": len(blob)}]
    write_glb(out_glb, nj, blob)
    return out_glb


# 0.54 (fix list 3): the game seats props and helmets on these sockets and expects them at rest;
# a turn keyed on a socket belongs on its deform parent (the fist / the head mesh turn with it)
SOCKETS = {"RightHand": "RightHand_d", "LeftHand": "LeftHand_d", "Head": "Head_d", "LeftForeArm": "LeftForeArm_d"}


def socket_rest_q(j, name):
    for nd in j["nodes"]:
        if nd.get("name") == name:
            return np.asarray(nd.get("rotation", [0.0, 0.0, 0.0, 1.0]), float)
    return None


def rest_sockets(frames, body, j):
    """Per frame, a socket's turn from its rest moves onto its deform parent: parent' = parent *
    socket * rest^-1, socket = rest. The socket's world transform is unchanged (its offset from the
    parent is zero), so a prop or helmet on it does not move; the parent's other children (fingers)
    keep their locals and turn with the fist."""
    out = None
    for sk, dp in SOCKETS.items():
        if sk not in body.names or dp not in body.names:
            continue
        r = socket_rest_q(j, sk)
        if r is None:
            continue
        r = _n(r)
        i_s, i_d = body.names[sk], body.names[dp]
        for k, f in enumerate(frames):
            qs = _n(np.asarray(f[i_s][1], float))
            if abs(float(qs @ r)) > 1.0 - 1e-9:
                continue
            if out is None:
                out = [[[e[0], e[1], e[2]] for e in fr] for fr in frames]
            fk = out[k]
            qd = _n(np.asarray(f[i_d][1], float))
            fk[i_d][1] = list(_n(q_mul(qd, q_mul(qs, q_inv(r)))))
            fk[i_s][1] = list(r)
    return frames if out is None else out


def socket_turns(clip, body):
    """Worst turn of each socket away from its rest over the clip, degrees."""
    an = clip.anim
    rep = {}
    for ch in an["channels"]:
        if ch["target"]["path"] != "rotation":
            continue
        nm = clip.j["nodes"][ch["target"]["node"]].get("name", "")
        if nm not in SOCKETS:
            continue
        r = socket_rest_q(body.j, nm)
        Q = accessor(clip.j, clip.b, an["samplers"][ch["sampler"]]["output"]).reshape(-1, 4)
        rep[nm] = round(max(math.degrees(2 * math.acos(min(1.0, abs(float(_n(q) @ _n(r)))))) for q in Q), 2)
    return rep


def joints_names(body):
    js = {body.j["nodes"][i].get("name", "") for i in body.joints}
    js |= body.descendants("Hips")
    return sorted(x for x in js if x)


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
        # 0.53 (fix list 1a): the mesh's own normals, skinned like the positions
        self.nrm = accessor(j, b, A["NORMAL"]).astype(float) if "NORMAL" in A else None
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

    def skin(self, g, mask=None, normals=False):
        mats = np.stack([g[i] @ self.ibm[k] for k, i in enumerate(self.joints)])
        jn, w, pos = (self.jnt, self.w, self.pos) if mask is None else (self.jnt[mask], self.w[mask], self.pos[mask])
        M = np.einsum("vk,vkab->vab", w, mats[jn])
        V = np.einsum("vab,vb->va", M[:, :3, :3], pos) + M[:, :3, 3]
        if not normals:
            return V
        if self.nrm is None:
            return V, vertex_normals(V, self.tris)
        nr = self.nrm if mask is None else self.nrm[mask]
        N = np.einsum("vab,vb->va", M[:, :3, :3], nr)
        return V, N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)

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


def hermite_scalar(times, vals, t):
    """Catmull-Rom through vals at times (zero tangent at both ends), evaluated at t."""
    if t <= times[0]:
        return float(vals[0])
    if t >= times[-1]:
        return float(vals[-1])
    i = max(j for j in range(len(times) - 1) if times[j] <= t)
    t0, t1 = times[i], times[i + 1]
    h = float(t1 - t0)

    def tan(j):
        if j == 0 or j == len(times) - 1:
            return 0.0
        return (vals[j + 1] - vals[j - 1]) / float(times[j + 1] - times[j - 1])
    u = (t - t0) / h
    h00, h10, h01, h11 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2
    return float(h00 * vals[i] + h10 * h * tan(i) + h01 * vals[i + 1] + h11 * h * tan(i + 1))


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

    def decompose(self, bone, q):
        """(flex, abduction, twist) in radians, the inverse of compose()."""
        J = self.J[bone]
        q = _n(q)
        d = _n(q_rot(q, J["c"]))
        fl, ab = self._proj(J, d)
        return fl, ab, self._twist(J, q, d)

    def compose(self, bone, fl, ab, tw):
        """Local rotation with this flex/abduction/twist (radians): angles() of it gives them back."""
        J = self.J[bone]
        d2 = self._unproj(J, fl, ab)
        d_rest = _n(q_rot(J["rest"], J["c"]))
        return _n(q_mul(q_mul(q_axis(d2, tw), _arc(d_rest, d2)), J["rest"]))

    def path(self, bone, times, qs, t, margin=0.0):
        """0.55: a smooth curve through the key rotations qs at times, run in the joint table's own
        angles (flex, abduction, twist, Catmull-Rom, zero tangent at both ends) instead of in
        quaternions. Keys inside the limits give in-betweens inside them (a box in these angles),
        and the twist is unwrapped key to key, so it cannot flip through 180 the long way round.
        With margin >= 0 every frame is also clamped that many degrees inside the limits."""
        A = [list(self.decompose(bone, q)) for q in qs]
        for i in range(1, len(A)):
            while A[i][2] - A[i - 1][2] > math.pi:
                A[i][2] -= 2 * math.pi
            while A[i][2] - A[i - 1][2] < -math.pi:
                A[i][2] += 2 * math.pi
        v = [hermite_scalar(times, [a[c] for a in A], t) for c in range(3)]
        if margin is not None and margin >= 0:
            L = [math.radians(max(0.0, x - margin)) for x in self.J[bone]["lim"]]
            v[0] = min(max(v[0], -L[1]), L[0])
            v[1] = min(max(v[1], -L[3]), L[2])
            v[2] = min(max(v[2], -L[4]), L[4])
        return self.compose(bone, *v)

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
    for k in EXTRAS_KEYS:            # 0.54 (fix list 9): every clip carries the 0.50 key set
        ex.setdefault(k, {} if k == "events" else None)
    an["extras"] = ex
    write_glb(glb_out, j, b)
    return ex


# 0.54 (fix list 9): the keys every clip's extras carry (as the 0.50 clips do); a strike's events
# hold "contact", a hit reaction's and a death's "hit"
EXTRAS_KEYS = ("seconds", "once", "move", "release", "label", "fps", "base_pose", "events", "state", "props",
               "frontage_m")


# --------------------------------------------------------------------------- the acceptance check
ACCEPT = {"lint_max": 15, "floor_tol": 0.001, "prop_depth": 0.015, "seam": 0.001, "death_s": 3.0,
          # 0.56 (their 0.53b): strikes ~2 s, contact ~1 s (the game plays them at native speed and takes
          # contact from the clip, clamped to 0.3-1.6 s); the 0.44 on-screen squeeze rule is gone
          "strike_s": (1.8, 2.2), "variant_hand_m": 0.08, "variant_foot_m": 0.10, "release": (0.45, 0.55), "contact_s": (0.3, 1.6), "on_screen_s": None,
          "limit_tol": 1.0, "pop_deg": 30.0,
          "pop_deg_body": 45.0, "float_tol": 0.02,
          "blade_board_gap": 0.01, "blade_over_board": 0.0}   # 0.45: gladius vs scutum (m)
# wrists/forearms (where pops show on a held prop) vs the rest
CHECK_VERSION = 6   # 0.53: props in the skin by mesh edges crossing skin triangles; 0.54: sockets at rest;
                    # 0.55: head yaw gate at the ends; 0.56: strikes ~2 s, contact 0.3-1.6 s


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


def vertex_normals(V, tris):
    fn = np.cross(V[tris[:, 1]] - V[tris[:, 0]], V[tris[:, 2]] - V[tris[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, tris[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


# 0.45 (their "After 0.44" 1): props against the skin, not capsules. What a held item may touch:
# its own hand and forearm, and the scabbard/sheathed hilt
SKIN_SKIP = {"RightHand": ("RightForeArm",), "LeftHand": ("LeftForeArm_d",), "LeftForeArm_d": ("LeftArm",),
             "LeftForeArm": ("LeftForeArm_d",),      # 0.53 (fix list 1): the aspis socket
             "RightForeArm": ("RightArm",)}
SKIN_SKIP_ALWAYS = ("Scabbard",)


def skin_skip_mask(body, socket):
    skip = set()
    for root in SKIN_SKIP.get(socket, ()) + SKIN_SKIP_ALWAYS:
        skip |= body.descendants(root)
    return np.isin(body.dominant, sorted(skip))


_RAY_DIRS = ((0, 1, 0), (0, -1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1), (0.6, 0.6, 0.5), (-0.6, 0.5, -0.6))


def inside_by_rays(V, tris, p, dirs=_RAY_DIRS):
    """0.47: is point p inside the skin? A ray from p crosses a closed surface an odd number of times
    from inside; the vote of eight rays rides over the open seams of clothing."""
    T = V[np.asarray(tris)]
    a, e1, e2 = T[:, 0], T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    odd = 0
    for d in dirs:
        d = np.asarray(d, float)
        h = np.cross(d[None], e2)
        det = np.einsum("ij,ij->i", e1, h)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        sv = p[None] - a
        u = np.einsum("ij,ij->i", sv, h) * inv
        q = np.cross(sv, e1)
        v = (q @ d) * inv
        t = np.einsum("ij,ij->i", e2, q) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6)
        odd += int(np.count_nonzero(hit)) % 2
    return odd * 2 > len(dirs)


def skin_depth(V, N, P, keep=None, k=1, reach=0.15, vote=1, confirm=None):
    """Deepest point of P under the skin V (vertex normals N): for each point the signed distance
    along the normals of its k nearest skin vertices (mean), inside = negative. Returns (depth_m,
    index of the deepest point, index of its nearest vertex)."""
    idx = np.arange(len(V)) if keep is None else np.flatnonzero(keep)
    lo, hi = P.min(0) - reach, P.max(0) + reach
    near = idx[np.all((V[idx] >= lo) & (V[idx] <= hi), axis=1)]
    if len(near) < k:
        return 0.0, None, None
    Vn, Nn = V[near], N[near]
    best = (0.0, None, None)
    for a in range(0, len(P), 256):
        Q = P[a:a + 256]
        d2 = ((Q[:, None, :] - Vn[None, :, :]) ** 2).sum(-1)
        kk = min(max(k, vote), len(near))      # 0.48: a thin prop far from the body has few near vertices
        nn = np.argpartition(d2, kk - 1, axis=1)[:, :kk]
        dn = np.sqrt(np.take_along_axis(d2, nn, 1))
        o = np.argsort(dn, axis=1)
        nn, dn = np.take_along_axis(nn, o, 1), np.take_along_axis(dn, o, 1)
        sds = np.einsum("pkc,pkc->pk", Q[:, None, :] - Vn[nn], Nn[nn])
        sd = sds[:, :k].mean(1)
        if vote > 1:    # 0.45: a thin shell (strap, rim, plume) flips one normal; inside only when most
            agree = (sds < 0).mean(1) >= 0.8      # of the nearest normals say so, and never deeper than
            sd = np.where(agree, np.maximum(sd, -dn[:, 0]), 0.0)   # the nearest skin point is far
        close = dn[:, 0] < reach
        sd = np.where(close, sd, 0.0)
        if confirm is not None:   # (tris, depth): a point deeper than depth counts only if rays agree
            tris_, tol_ = confirm
            for _ in range(12):
                i = int(np.argmin(sd))
                if -sd[i] <= tol_:
                    break
                if inside_by_rays(V, tris_, Q[i]):
                    break
                # a false reading comes from one patch of skin: drop every point read off it
                sd[nn[:, 0] == nn[i, 0]] = 0.0
                sd[i] = 0.0
        i = int(np.argmin(sd))
        if -sd[i] > best[0]:
            best = (float(-sd[i]), a + i, int(near[nn[i, 0]]))
    return best


def _grid_pairs(lo_a, hi_a, lo_b, hi_b, h):
    """Candidate (a, b) pairs whose AABBs share a grid cell of size h."""
    def cells(lo, hi):
        i0 = np.floor(lo / h).astype(np.int64)
        i1 = np.floor(hi / h).astype(np.int64)
        span = i1 - i0 + 1
        cnt = span.prod(1)
        obj = np.repeat(np.arange(len(lo)), cnt)
        off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        sp = span[obj]
        ox = off // (sp[:, 1] * sp[:, 2])
        oy = (off // sp[:, 2]) % sp[:, 1]
        oz = off % sp[:, 2]
        c = i0[obj] + np.stack([ox, oy, oz], 1)
        key = (c[:, 0] + 2 ** 20) * 2 ** 42 + (c[:, 1] + 2 ** 20) * 2 ** 21 + (c[:, 2] + 2 ** 20)
        return obj, key
    oa, ka = cells(lo_a, hi_a)
    ob, kb = cells(lo_b, hi_b)
    o = np.argsort(kb, kind="stable")
    kb, ob = kb[o], ob[o]
    l = np.searchsorted(kb, ka, "left")
    r = np.searchsorted(kb, ka, "right")
    n = r - l
    A_ = np.repeat(oa, n)
    B_ = ob[np.repeat(l, n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))]
    if not len(A_):
        return A_, B_
    pr = np.unique(A_.astype(np.int64) * (len(lo_b) + 1) + B_)
    return pr // (len(lo_b) + 1), pr % (len(lo_b) + 1)


def mesh_edges(tris):
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    return np.unique(np.sort(e, 1), axis=0)


def prop_cross_depth(V, N, tris, keep_tri, P, edges, h=0.05):
    """0.53 (fix list 1b): a prop in the skin is a prop mesh edge crossing a skin triangle.
    Moller-Trumbore on (edge, triangle) pairs sharing a grid cell. At each crossing the skin's own
    normal (the mesh NORMAL, skinned, barycentric) says which end is inside. Inside: the chord of an
    edge that goes in and out again (a shaft through a helmet), an end left inside, and every prop
    vertex joined to such an end by edges that cross nothing. Depth (reported, not the gate): the
    farthest of those from the nearest skin vertex, where most nearby normals and ray parity agree.
    The gate is any crossing at all. Returns (depth_m, a skin vertex where it is or None, number of
    crossing edges, skin vertices of the crossed triangles)."""
    T = np.flatnonzero(keep_tri)
    lo_p, hi_p = P.min(0) - h, P.max(0) + h
    tv = V[tris[T]]
    tlo, thi = tv.min(1), tv.max(1)
    near = np.all((thi >= lo_p) & (tlo <= hi_p), 1)
    T, tv, tlo, thi = T[near], tv[near], tlo[near], thi[near]
    if not len(T):
        return 0.0, None, 0, ()
    a, b = P[edges[:, 0]], P[edges[:, 1]]
    elo, ehi = np.minimum(a, b), np.maximum(a, b)
    ei, ti = _grid_pairs(elo, ehi, tlo, thi, h)
    if not len(ei):
        return 0.0, None, 0, ()
    ok = np.all((ehi[ei] >= tlo[ti]) & (elo[ei] <= thi[ti]), 1)
    ei, ti = ei[ok], ti[ok]
    o = a[ei]
    d = b[ei] - o
    t0 = tv[ti, 0]
    e1, e2 = tv[ti, 1] - t0, tv[ti, 2] - t0
    hv = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, hv)
    good = np.abs(det) > 1e-14
    inv = np.where(good, 1.0 / np.where(good, det, 1.0), 0.0)
    sv = o - t0
    u = np.einsum("ij,ij->i", sv, hv) * inv
    q = np.cross(sv, e1)
    v = np.einsum("ij,ij->i", d, q) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    hit = good & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)
    if not hit.any():
        return 0.0, None, 0, ()
    ei, ti, u, v, t, d = ei[hit], ti[hit], u[hit], v[hit], t[hit], d[hit]
    tri = tris[T[ti]]
    n = (1 - u - v)[:, None] * N[tri[:, 0]] + u[:, None] * N[tri[:, 1]] + v[:, None] * N[tri[:, 2]]
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    going_in = np.einsum("ij,ij->i", d, n) < 0          # a -> b passes from outside to inside
    X = a[ei] + t[:, None] * d
    order = np.lexsort((t, ei))
    ei, t, going_in, X, tri = ei[order], t[order], going_in[order], X[order], tri[order]
    starts = np.flatnonzero(np.r_[True, ei[1:] != ei[:-1]])
    ends = np.r_[starts[1:], len(ei)]
    crossing_edges = set(int(x) for x in ei)
    crossed = tuple(sorted(set(int(x) for x in tri[:, 0])))      # a skin vertex of each crossed triangle
    inside, probes = set(), []
    for s0, s1 in zip(starts, ends):
        e = int(ei[s0])
        pa, pb = P[edges[e, 0]], P[edges[e, 1]]
        state = None
        for k in range(s0, s1):
            if going_in[k]:
                state = k
            else:
                if state is not None:      # in and out again: sample the chord between
                    for w in (0.25, 0.5, 0.75):
                        probes.append(X[state] + w * (X[k] - X[state]))
                else:                      # out at k: the a end was inside
                    inside.add(int(edges[e, 0]))
                state = None
        if state is not None:              # still inside at the b end
            inside.add(int(edges[e, 1]))
    if inside:      # flood along edges that cross nothing
        free = np.array([i not in crossing_edges for i in range(len(edges))])
        adj = {}
        for x, y in edges[free]:
            adj.setdefault(int(x), []).append(int(y))
            adj.setdefault(int(y), []).append(int(x))
        seen = set(inside)
        stack = list(inside)
        while stack:
            x = stack.pop()
            for y in adj.get(x, ()):
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        probes.extend(P[sorted(seen)])
    if not probes:
        return 0.0, crossed[0], len(crossing_edges), crossed
    # depth: how far under the skin, the distance to the nearest skin vertex (kept or not: an arm
    # next to the chest still bounds what is "inside" the chest). A probe counts only where most of
    # its 6 nearest skin normals agree it is under them: a crossing read the wrong way round at an
    # open shell (fingers, a strap) would otherwise flood a whole shaft "inside".
    Q = np.asarray(probes)
    lo, hi = Q.min(0) - 0.25, Q.max(0) + 0.25
    cand = np.flatnonzero(np.all((V >= lo) & (V <= hi), 1))
    if len(cand) < 6:
        return 0.0, crossed[0], len(crossing_edges), crossed
    best, where = 0.0, None
    for c0 in range(0, len(Q), 256):
        q = Q[c0:c0 + 256]
        d2 = ((q[:, None, :] - V[cand][None]) ** 2).sum(-1)
        nn = np.argpartition(d2, 5, axis=1)[:, :6]
        sd = np.einsum("pkc,pkc->pk", q[:, None, :] - V[cand][nn], N[cand][nn])
        under = (sd < 0).mean(1) >= 0.67
        dd = np.sqrt(d2.min(1))
        j = np.argmin(d2, 1)
        dd = np.where(under, dd, 0.0)
        for _ in range(12):     # a deep reading must also be inside by ray parity (layered shells)
            i = int(np.argmax(dd))
            if dd[i] <= max(best, 0.03) or inside_by_rays(V, tris, q[i]):
                break
            dd[i] = 0.0
        i = int(np.argmax(dd))
        if dd[i] > best:
            best, where = float(dd[i]), int(cand[j[i]])
    return best, (where if where is not None else crossed[0]), len(crossing_edges), crossed


def on_screen_s(seconds, contact_frac, fps=FPS):
    """How long a strike plays on screen: the game plays frames 3..contact in 0.5 s, rate never
    below 0.5 (spec 042, After 0.44 item 3)."""
    n = seconds * fps
    cf = 1 + contact_frac * n
    rate = max(0.5, (cf - 3) / 15.0)
    return seconds / rate


def check_clip(clip_glb, body_glb, kind, props=None, guard_glb=None, step=1, accept=None, contact=None,
               prop_frames=None):
    """The pack's acceptance check on one exported clip.
    kind: "loop" (idle, guard, run), "strike" (once, ~1 s, contact at 30-33 %), "once" (impact...),
    "death". props: {item: model_glb} seated by the game rule. guard_glb: the clip whose first frame
    every combat clip starts and ends on. prop_frames (0.47): {item: (t0, t1)} seconds in which the
    item is shown (a drawn or sheathed gladius); outside them it is not checked. accept["side_clear"]
    (0.47): the farthest a shown prop may reach sideways from the hips (the neighbour's space in the
    line, body x). accept["frontage"] (0.49): neighbour clearance, skin and shown props sideways from
    the file line against accept["clear"] = (left, right) (the guard's own reach) or half the frontage.
    Returns {"ok", "fails", ...measures}."""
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
    prop_mesh = {}      # 0.53: whole prop meshes for the edge-crossing check
    for item, model in (props or {}).items():
        pts = model_points(model)
        prop_xfs[item] = (prop_xf(item, pts.min(0), pts.max(0)), pts[::max(1, len(pts) // 600)])
        mv, mt = model_mesh(model)
        prop_mesh[item] = (mv, mesh_edges(mt))
    depth = {k: [] for k in prop_xfs}
    cross = {k: [] for k in prop_xfs}       # 0.53: frames where the prop mesh crosses the skin
    # 0.52: any weapon / shield pair (accept["board_pair"]); the blade as a segment of model points
    # (accept["blade_pts"][weapon] = (point, guard)), the gladius's own by default
    w_it, s_it = A.get("board_pair") or ("gladius", "scutum")
    seg_m = (A.get("blade_pts") or {}).get(w_it, ((0.0, 0.0, 0.0), (0.0, 0.55, 0.0)))
    board = Board(props[s_it]) if {s_it, w_it} <= set(prop_xfs) and kind != "death" else None
    blade_gap, arm_gap, over_n = [], [], []
    skip_masks = {k: skin_skip_mask(body, ITEMS[k]["socket"]) for k in prop_xfs}
    under = {}
    side = {}
    lat = [None, None]          # 0.49: lateral extent (skin and shown props) from the file line
    x_line = None
    # 0.57: a stance variant stands on the file line of the stance it varies (its weight shift moves its
    # hips, not the man's place in the line)
    _var = (clip.extras or {}).get("variant")
    if isinstance(_var, dict) and _var.get("of"):
        from . import poses as _poses
        _gv = _poses.globals_of(body, _poses.locals_of(body, _poses.resolve(_var["of"], A.get("culture", "roman"))))
        x_line = float(_gv[body.names["Hips"]][0, 3])
    caps = capsules(body)
    first = last = None
    jump = {}
    accel, accel_at = {}, {}
    prev_loc, prev_d = None, {}
    for k_t, t in enumerate(clip.times()):
        loc = body.locals_at(clip, t)
        if prev_loc is not None:
            for bn in lim.J:
                i = body.names[bn]
                a, b = _n(prev_loc[i][1]), _n(loc[i][1])
                ang = math.degrees(2 * math.acos(min(1.0, abs(float(a @ b)))))
                jump[bn] = max(jump.get(bn, 0.0), ang)
                d = _n(q_mul(b, q_inv(a)))          # 0.55: the turn this frame vs the frame before's
                if bn in prev_d:
                    acc = math.degrees(2 * math.acos(min(1.0, abs(float(d @ prev_d[bn])))))
                    if acc > accel.get(bn, 0.0):
                        accel[bn], accel_at[bn] = acc, k_t
                prev_d[bn] = d
        prev_loc = loc
    rep["max_jump_deg"] = {k: round(v, 1) for k, v in sorted(jump.items(), key=lambda kv: -kv[1])[:4]}
    # 0.55 (fix list 2, 5): a pop as the game's lint sees it, a sudden change of a joint's speed
    # (the turn of one frame against the turn of the frame before); reported, not gated
    rep["max_accel_deg"] = {k: [round(v, 1), accel_at[k]] for k, v in sorted(accel.items(), key=lambda kv: -kv[1])[:4]}
    rep["accel_pops"] = {k: [round(v, 1), accel_at[k]] for k, v in accel.items() if v > A.get("pop_accel_deg", 15.0)}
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
        if A.get("frontage") is not None:
            if x_line is None:
                x_line = float(g[body.names["Hips"]][0, 3])
            xs = [V[:, 0]]
        body_low.append(float(V[:, 1].min()))
        loc = body.locals_at(clip, t)
        for bn in lim.J:
            e = lim.excess(bn, loc[body.names[bn]][1])
            if e > A["limit_tol"]:
                over.setdefault(bn, []).append((k_t, e))
        if prop_xfs:
            Nv = body.skin(g, normals=True)[1]
            shown = {it for it in prop_xfs if not prop_frames or it not in prop_frames
                     or prop_frames[it][0] - 1e-6 <= t <= prop_frames[it][1] + 1e-6}
            hx = g[body.names["Hips"]][0, 3]
            for item, (xf, pts) in prop_xfs.items():
                if item not in shown:
                    continue
                sock = ITEMS[item]["socket"]
                G = g[body.names[sock]] @ xf
                P = pts @ G[:3, :3].T + G[:3, 3]
                if kind != "death":       # a falling man: only the floor is checked
                    # 0.47: most of the 6 nearest normals must agree (an inner shell under the chest
                    # once read a fist 13 cm in front of it as 13 cm inside)
                    keep = ~skip_masks[item]
                    # 0.48: a hand-over: while both fists are on one shaft, the other hand's fist and
                    # wrist close round it too (accept["share_grip"] = {item: (socket, t0, t1)})
                    sg = (A.get("share_grip") or {}).get(item)
                    if sg and sg[1] - 1e-6 <= t <= sg[2] + 1e-6:
                        keep = keep & ~skin_skip_mask(body, sg[0])
                    # 0.53 (fix list 1): the gate is prop mesh edges crossing skin triangles
                    mv, me = prop_mesh[item]
                    PM = mv @ G[:3, :3].T + G[:3, 3]
                    dp, vi, nx, crossed = prop_cross_depth(V, Nv, body.tris, keep[body.tris].all(1), PM, me)
                    if nx:
                        cross[item].append((k_t, nx, round(1000 * dp, 1),
                                            sorted({str(body.dominant[c]) for c in crossed})))
                    depth[item].append((dp, body.dominant[vi] if vi is not None else None, k_t))
                if P[:, 1].min() < floor - A["floor_tol"]:
                    under[item] = max(under.get(item, 0.0), floor - float(P[:, 1].min()))
                if A.get("frontage") is not None:
                    xs.append(P[:, 0])
                if A.get("side_from", 0.0) - 1e-6 <= t <= A.get("side_to", 1e9) + 1e-6:
                    side[item] = max(side.get(item, 0.0), float(np.abs(P[:, 0] - hx).max()))
            if board is not None and {w_it, s_it} <= shown:
                Gs = g[body.names[ITEMS[s_it]["socket"]]] @ prop_xfs[s_it][0]
                Gg = g[body.names[ITEMS[w_it]["socket"]]] @ prop_xfs[w_it][0]
                tip = Gg[:3, :3] @ np.asarray(seg_m[0], float) + Gg[:3, 3]
                grd = Gg[:3, :3] @ np.asarray(seg_m[1], float) + Gg[:3, 3]
                blade_gap.append(board.gap(Gs, tip, grd))
                arm_gap.append(board.gap(Gs, g[body.names["RightForeArm"]][:3, 3], g[body.names["RightHand"]][:3, 3]))
                bp = tip[None] + np.linspace(0, 1, 23)[:, None] * (grd - tip)[None]
                over_n.append(board.over(Gs, bp))
        if A.get("frontage") is not None:
            xa = np.concatenate(xs) - x_line
            lat[0] = max(lat[0] if lat[0] is not None else -1e9, float(xa.max()))
            lat[1] = max(lat[1] if lat[1] is not None else -1e9, float(-xa.min()))
    if A.get("frontage") is not None and lat[0] is not None:
        # 0.49: neighbour clearance. In a line the next file stands `frontage` m to either side; a
        # clip may take no more room sideways than half the frontage or than the guard itself takes
        # (accept["clear"] = (left, right) from the guard, the scutum already overlaps the next man)
        fl = A["frontage"]
        cl, cr = A.get("clear") or (fl / 2, fl / 2)
        lim_l, lim_r = max(cl, fl / 2) + A.get("clear_tol", 0.03), max(cr, fl / 2) + A.get("clear_tol", 0.03)
        rep["frontage_m"] = fl
        rep["lateral_m"] = {"left": round(lat[0], 3), "right": round(lat[1], 3),
                            "left_limit": round(lim_l, 3), "right_limit": round(lim_r, 3)}
        if lat[0] > lim_l + 1e-6:
            fails.append(f"reaches {lat[0]:.2f} m to his left of the file line (neighbour at {fl} m, limit {lim_l:.2f})")
        if lat[1] > lim_r + 1e-6:
            fails.append(f"reaches {lat[1]:.2f} m to his right of the file line (neighbour at {fl} m, limit {lim_r:.2f})")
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
            worst = max(d for d, _, _ in ds)
            cs = cross[item]
            rep[f"{item}_in_body_mm"] = round(1000 * worst, 1)
            rep[f"{item}_in_body_frames"] = len(cs)
            rep[f"{item}_in_body_where"] = sorted({w for c in cs for w in c[3]})
            rep[f"{item}_in_body_at"] = [[k, d, w] for k, nx, d, w in cs]
            rep[f"{item}_skin_crossings"] = [[k, nx] for k, nx, d, w in cs]
            if len(cs) > A.get("prop_cross_frames", 0):
                fails.append(f"{item} crosses the skin ({len(cs)} frames, about {1000 * worst:.0f} mm deep, "
                             f"{', '.join(rep[f'{item}_in_body_where'][:4])})")
    if board is not None and blade_gap:
        # 0.45: the gladius never touches or crosses its own scutum, and (strikes) never lies across
        # the board's face: from the front a blade over the board reads as a blade through it
        rep[f"{w_it}_{s_it}_gap_mm"] = round(1000 * min(blade_gap), 1)
        rep[f"forearm_{s_it}_gap_mm"] = round(1000 * min(arm_gap), 1)
        seg = 0.55 / 22 if w_it == "gladius" else \
            float(np.linalg.norm(np.subtract(seg_m[1], seg_m[0]))) * float(np.linalg.norm(prop_xfs[w_it][0][:3, 1])) / 22
        ov = f"{w_it}_over_{s_it}"
        rep[ov + "_cm"] = round(100 * seg * max(over_n), 1)
        rep[ov + "_frames"] = sum(1 for n in over_n if n)
        if min(blade_gap) < A["blade_board_gap"]:
            fails.append(f"{w_it} {1000 * min(blade_gap):.0f} mm from the {s_it} (touches or crosses it)")
        if min(arm_gap) < A["blade_board_gap"]:
            fails.append(f"weapon arm {1000 * min(arm_gap):.0f} mm from the {s_it}")
        if A.get("blade_over_board") is not None and rep[ov + "_cm"] > 100 * A["blade_over_board"]:
            fails.append(f"{w_it} lies {rep[ov + '_cm']:.0f} cm across the {s_it} face ({rep[ov + '_frames']} frames)")
    if A.get("side_clear") is not None:
        for item, v in side.items():
            if item not in A.get("side_items", ("gladius",)):
                continue
            rep[f"{item}_side_m"] = round(v, 3)
            if v > A["side_clear"] + 1e-6:
                fails.append(f"{item} reaches {v:.2f} m to the side (neighbour's space past {A['side_clear']} m)")
        # 0.48: an item carried behind the shield (a spare pilum) may reach as far as the board itself
        # does, no farther: the board already takes that space in the line
        for item, cover in (A.get("side_within") or {}).items():
            if item in side and cover in side:
                rep[f"{item}_side_m"] = round(side[item], 3)
                rep[f"{cover}_side_m"] = round(side[cover], 3)
                if side[item] > side[cover] + 1e-6:
                    fails.append(f"{item} reaches {side[item]:.2f} m to the side, past the {cover} ({side[cover]:.2f} m)")
    for item, u in under.items():
        rep[f"{item}_under_floor_mm"] = round(1000 * u, 1)
        fails.append(f"{item} {1000 * u:.0f} mm under the floor")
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
    # 0.45: a clip names the library pose it starts and ends on (extras.base_pose); a once-clip
    # without one, or with ends off it, is refused
    if kind in ("strike", "once", "death") or (clip.extras or {}).get("base_pose"):
        from . import poses as _poses
        ends = _poses.check_ends(clip_glb, body, tol=A["seam"], culture=A.get("culture", "roman"))
        rep["base_pose"] = {k: v for k, v in ends.items() if k not in ("ok", "fails")}
        fails += ends["fails"]
    # 0.57 (their spec 053, 0.54): a stance variant starts close to the stance it varies (extras.variant.of),
    # so the game cuts from it into any strike that starts on that stance with a short crossfade
    var = (clip.extras or {}).get("variant")
    if isinstance(var, dict) and var.get("of"):
        from . import poses as _poses
        Pv = _poses.resolve(var["of"], A.get("culture", "roman"))
        gb = _poses.globals_of(body, _poses.locals_of(body, Pv))
        gv = body.globals(clip, 0.0)
        far = {}
        for part, bones, lim in (("hands", ("LeftHand_d", "RightHand_d"), A["variant_hand_m"]),
                                 ("feet", ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase"), A["variant_foot_m"])):
            m = max(float(np.linalg.norm(gv[body.names[b]][:3, 3] - gb[body.names[b]][:3, 3])) for b in bones)
            far[part] = round(1000 * m, 1)
            if m > lim + 1e-6:
                fails.append(f"variant: {part} {1000 * m:.0f} mm off {var['of']} at the first frame "
                             f"(limit {1000 * lim:.0f} mm)")
        rep["variant_vs_base_mm"] = far
    if kind == "death" and clip.seconds > A["death_s"] + 1e-6:
        fails.append(f"death {clip.seconds:.2f} s > {A['death_s']} s")
    if kind == "strike":
        lo, hi = A["strike_s"]
        if not lo <= clip.seconds <= hi:
            fails.append(f"strike {clip.seconds:.2f} s, expected {lo}-{hi} s")
        rel = clip.extras.get("release") if contact is None else contact
        if rel is None or not A["release"][0] <= rel <= A["release"][1]:
            fails.append(f"contact at {rel}, expected {A['release'][0]}-{A['release'][1]} of the clip")
        if rel is not None:
            ev_c = ((clip.extras or {}).get("events") or {}).get("contact")
            rep["contact_s"] = round(float(ev_c["time_s"]) if isinstance(ev_c, dict) and "time_s" in ev_c
                                     else rel * clip.seconds, 3)
            lo_c, hi_c = A["contact_s"]
            if not lo_c - 1e-6 <= rep["contact_s"] <= hi_c + 1e-6:
                fails.append(f"contact at {rep['contact_s']:.2f} s, the game clamps it to {lo_c}-{hi_c} s")
        if rel is not None and A.get("on_screen_s"):
            rep["on_screen_s"] = round(on_screen_s(clip.seconds, rel), 3)
            if rep["on_screen_s"] > A["on_screen_s"]:
                fails.append(f"plays {rep['on_screen_s']:.2f} s on screen (frames 3..contact in 0.5 s), limit {A['on_screen_s']} s")
    if A.get("once_s_max") and kind == "once" and clip.seconds > A["once_s_max"] + 1e-6:
        fails.append(f"{clip.seconds:.2f} s, limit {A['once_s_max']} s")
    # 0.55 (their spec 053): the head looks forward at the ends of a loop and of a clip that ends on
    # a base pose: head yaw against the chest within head_gate_deg, or (marching, the trunk swinging
    # under a steady head) the head held on the line the man faces (world +Z)
    bp = (clip.extras or {}).get("base_pose")
    bp_end = bp.get("end") if isinstance(bp, dict) else bp
    bp_start = bp.get("start") if isinstance(bp, dict) else bp
    t_all = clip.times()
    head = {}
    for tag, t_, on in (("start", t_all[0], kind == "loop" or bp_start), ("end", t_all[-1], kind == "loop" or bp_end)):
        g_ = body.globals(clip, t_)
        vc = head_yaw_vs_chest(body, g_)
        vw = bone_yaw_deg(body, g_, HEAD_BONE)
        head[tag] = {"vs_chest": round(vc, 1), "world": round(vw, 1), "gated": bool(on)}
        if on and min(abs(vc), abs(vw)) > A.get("head_gate_deg", 8.0):
            fails.append(f"head yaw vs chest at {tag} {vc:.1f} deg > {A.get('head_gate_deg', 8.0):.0f} (world {vw:.1f})")
    rep["head_yaw_deg"] = head
    rep["socket_turn_deg"] = socket_turns(clip, body)       # 0.54 (fix list 3)
    moved = {k: v for k, v in rep["socket_turn_deg"].items() if v > A.get("socket_deg", 0.5)}
    if moved:
        fails.append("sockets turned (keep them at rest, turn the _d bone): "
                     + ", ".join(f"{k} {v:.1f} deg" for k, v in moved.items()))
    for k in EXTRAS_KEYS:
        if k not in clip.extras:
            fails.append(f"extras: no {k}")
    if not clip.name.startswith(("male/", "female/")):
        fails.append(f"animation name {clip.name!r} is not <gender>/<clip_id>")
    rep["fails"] = fails
    rep["ok"] = not fails
    return rep


# --------------------------------------------------------------------------- 0.45: wrist twist into the forearm
TWIST_PAIRS = {"R": ("RightForeArm", "RightHand_d"), "L": ("LeftForeArm_d", "LeftHand_d")}


def _write_accessor(j, b, i, v):
    a = j["accessors"][i]
    bv = j["bufferViews"][a["bufferView"]]
    dt = np.dtype(_CT[a["componentType"]])
    n = _NC[a["type"]]
    assert bv.get("byteStride", dt.itemsize * n) == dt.itemsize * n, "strided accessor"
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    raw = np.asarray(v, dt).reshape(a["count"], n).tobytes()
    b[off:off + len(raw)] = raw
    if "min" in a:
        a["min"] = [float(x) for x in np.asarray(v).reshape(a["count"], n).min(0)]
        a["max"] = [float(x) for x in np.asarray(v).reshape(a["count"], n).max(0)]


def twist_to_forearm(clip_glb, body_glb, out_glb=None, sides=("R", "L"), step_deg=2.0, smooth=2.0, keep=None, loop=False,
                     ramp=5, max_step=7.0):
    """Their After 0.44 item 7: the twist a wrist (hand_d) carries past its limit moves into its
    forearm, about the forearm's own long axis, the hand's global turn unchanged (so the item in
    it does not move). Per frame the split with the least over both limits, kept continuous and
    smoothed; frames listed in `keep` (0-based, e.g. the shared guard's ends) are left as they are.
    Returns {side: {"before": (fa, wr) worst excess deg, "after": ...}}."""
    body = body_glb if isinstance(body_glb, Body) else Body(body_glb)
    lim = Limits(body)
    j, b = read_glb(clip_glb)
    an = j["animations"][0]
    by = {}
    for ch in an["channels"]:
        if ch["target"]["path"] == "rotation":
            by[j["nodes"][ch["target"]["node"]].get("name", "")] = an["samplers"][ch["sampler"]]
    rep = {}
    keep = set(keep or ())
    for side in sides:
        fa, wr = TWIST_PAIRS[side]
        if fa not in by or wr not in by or fa not in lim.J or wr not in lim.J:
            continue
        sf, sw = by[fa], by[wr]
        tf, tw_ = accessor(j, b, sf["input"])[:, 0], accessor(j, b, sw["input"])[:, 0]
        if len(tf) != len(tw_) or np.abs(tf - tw_).max() > 1e-4:
            rep[side] = "skipped: forearm and wrist keyed at different times"
            continue
        Qf, Qw = accessor(j, b, sf["output"]).astype(float), accessor(j, b, sw["output"]).astype(float)
        c = lim.J[fa]["c"]
        exc = lambda qf, qw: (lim.excess(fa, qf), lim.excess(wr, qw))
        cand = np.arange(-180.0, 180.0 + 1e-6, step_deg)
        th, prev = [], 0.0
        before = [exc(Qf[k], Qw[k]) for k in range(len(Qf))]
        for k in range(len(Qf)):
            if k in keep:
                th.append(0.0)
                prev = 0.0
                continue
            best = None
            for a_ in cand:
                T = q_axis(c, math.radians(a_))
                ef, ew = exc(q_mul(Qf[k], T), q_mul(q_inv(T), Qw[k]))
                cost = ef * ef + ew * ew + 0.01 * (a_ - prev) ** 2 + 0.0005 * a_ * a_
                if best is None or cost < best[0]:
                    best = (cost, a_)
            th.append(best[1])
            prev = best[1]
        th = np.array(th)
        if smooth:
            sm = th.copy()
            idx = np.arange(len(th))
            for k in range(len(th)):
                if k in keep:
                    continue
                w = np.exp(-0.5 * ((idx - k) / smooth) ** 2)
                sm[k] = float((w * th).sum() / w.sum())
            th = sm
        if keep:            # eased into the kept frames, not snapped to 0 on them
            for k in range(len(th)):
                dk = min(abs(k - kk) for kk in keep)
                u = min(1.0, dk / float(ramp))
                th[k] *= u * u * (3 - 2 * u)
        for _ in range(3):  # no more than max_step a frame (a forearm pop is worse than a little excess)
            for k in range(1, len(th)):
                th[k] = min(max(th[k], th[k - 1] - max_step), th[k - 1] + max_step)
            for k in range(len(th) - 2, -1, -1):
                th[k] = min(max(th[k], th[k + 1] - max_step), th[k + 1] + max_step)
            for kk in keep:
                th[kk] = 0.0
        if loop:
            th[-1] = th[0]
        for k in range(len(Qf)):
            T = q_axis(c, math.radians(th[k]))
            Qf[k], Qw[k] = _n(q_mul(Qf[k], T)), _n(q_mul(q_inv(T), Qw[k]))
        _write_accessor(j, b, sf["output"], Qf)
        _write_accessor(j, b, sw["output"], Qw)
        after = [exc(Qf[k], Qw[k]) for k in range(len(Qf))]
        rep[side] = {"before_deg": [round(max(x[0] for x in before), 1), round(max(x[1] for x in before), 1)],
                     "after_deg": [round(max(x[0] for x in after), 1), round(max(x[1] for x in after), 1)],
                     "twist_moved_deg": [round(float(th.min()), 1), round(float(th.max()), 1)]}
    write_glb(out_glb or clip_glb, j, b)
    return rep


# ---------------------------------------------------------------- 0.55: head yaw vs chest
HEAD_BONE, CHEST_BONE = "Head_d", "Spine2"


def bone_yaw_deg(body, g, name):
    """Yaw (deg, + = to the soldier's left, +X) of the bone's rest-forward (+Z) in pose g."""
    i = body.names[name]
    R = g[i][:3, :3] @ np.linalg.inv(body.rest_g[i][:3, :3])
    v = R @ np.array([0.0, 0.0, 1.0])
    return float(np.degrees(np.arctan2(v[0], v[2])))


def head_yaw_vs_chest(body, g):
    """Their spec 053: the head's look to the side against the chest, deg (+ = left)."""
    d = bone_yaw_deg(body, g, HEAD_BONE) - bone_yaw_deg(body, g, CHEST_BONE)
    return float((d + 180.0) % 360.0 - 180.0)
