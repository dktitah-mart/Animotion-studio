"""Scabbard and sheathed hilt on their own bones in the game body (no Blender needed).

The hastatus body (models/studio_src/mh_roman_1/body.glb) has the scabbard and the sheathed gladius
hilt skinned to Hips. In the game the crowd is drawn from VAT that VatBake (scripts/vat_bake.gd)
bakes from body.glb + the clip's skeleton GLB, so a Blender shape key never reaches it: the hilt
stayed on the hip while the drawn sword was in the hand, and the scabbard did not swing.

patch_body() writes a copy of body.glb where
  - two bones are added under Hips: "Scabbard" (pivot at the upper suspension) and, under it,
    "SheathedHilt" (at the scabbard mouth), with the same rest as in the clip GLB;
  - the scabbard vertices are skinned 100% to Scabbard, the sheathed hilt's to SheathedHilt.
Nothing else changes: vertex count and order, positions, normals, UVs, indices and every other
weight stay byte for byte (VatBake checks meta.vertices against the body; VAT rows follow vertex order).

march_stop_draw keys SheathedHilt's scale to ~0 from the grip frame (the hilt folds into a point
inside the scabbard mouth) and Scabbard's turn while the blade slides out, so VatBake bakes both:
no game code, no new socket. Other clips have no channels for these bones: they stay at rest,
hilt on the hip.

skin_check() is a numpy copy of VatBake._frame's skinning (rest TRS of the body, clip channels by
node name, globals x inverse bind, linear blend) used to check the patched body with the clip.
"""
import json
import struct

import numpy as np

SCAB_BONE = "Scabbard"
HILT_BONE = "SheathedHilt"

_CT = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def read_glb(path):
    b = open(path, "rb").read()
    if b[:4] != b"glTF":
        raise ValueError(f"{path}: not a GLB")
    jl = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20:20 + jl])
    o = 20 + jl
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


def _view(j, b, i):
    """Writable strided numpy view of accessor i (count x components)."""
    a = j["accessors"][i]
    bv = j["bufferViews"][a["bufferView"]]
    dt = np.dtype(_CT[a["componentType"]])
    n = _NC[a["type"]]
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    st = bv.get("byteStride", dt.itemsize * n)
    buf = np.frombuffer(b, np.uint8)
    raw = buf[off:off + st * (a["count"] - 1) + dt.itemsize * n]
    return np.lib.stride_tricks.as_strided(raw.view(dt) if st % dt.itemsize == 0 and off % dt.itemsize == 0 else raw,
                                           (a["count"], n), (st, dt.itemsize), writeable=True)


def accessor(j, b, i):
    a = j["accessors"][i]
    v = np.array(_view(j, b, i))
    if a.get("normalized"):
        v = v.astype(np.float64) / np.iinfo(v.dtype).max
    return v


def _quat_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _trs(t, r, s):
    m = np.eye(4)
    m[:3, :3] = _quat_mat(r) * np.asarray(s, float)[None, :]
    m[:3, 3] = t
    return m


def _node_trs(n):
    return (np.array(n.get("translation", [0, 0, 0]), float), np.array(n.get("rotation", [0, 0, 0, 1]), float),
            np.array(n.get("scale", [1, 1, 1]), float))


def _parents(j):
    p = {}
    for i, n in enumerate(j["nodes"]):
        for c in n.get("children", []):
            p[c] = i
    return p


def _names(j):
    return {n.get("name", ""): i for i, n in enumerate(j["nodes"])}


def _rest_glob(j, i, par):
    m = _trs(*_node_trs(j["nodes"][i]))
    return _rest_glob(j, par[i], par) @ m if i in par else m


def _skinned_node(j):
    return next(i for i, n in enumerate(j["nodes"]) if "mesh" in n and "skin" in n)


def match_vertices(pos, pts, tol=2e-5):
    """Indices of the body vertices (gltf POSITION) that sit on any of pts (gltf axes)."""
    key = lambda p: tuple(np.round(np.asarray(p) / tol).astype(np.int64))
    want = {key(p) for p in pts}
    out = []
    for i, p in enumerate(pos):
        k = key(p)
        if k in want or any((k[0] + dx, k[1] + dy, k[2] + dz) in want
                            for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)):
            out.append(i)
    return np.array(out, int)


def patch_body(body_glb, rest_glb, out_glb, scab_pts, hilt_pts, hips="Hips"):
    """body_glb + bones Scabbard / SheathedHilt (rest taken from rest_glb, a rest-pose export of the same rig) -> out_glb.
    scab_pts / hilt_pts: rest positions (gltf mesh axes) of the scabbard and hilt vertices."""
    j, b = read_glb(body_glb)
    cj, _ = read_glb(rest_glb)
    names, cnames = _names(j), _names(cj)
    par, cpar = _parents(j), _parents(cj)
    rep = {}
    # the clip's skeleton must have the body's rest down to Hips, or its channels would not fit
    i = names[hips]
    while True:
        ci = cnames[j["nodes"][i].get("name", "")]
        for a, c in zip(_node_trs(j["nodes"][i]), _node_trs(cj["nodes"][ci])):
            if np.abs(a - c).max() > 1e-4 and np.abs(a + c).max() > 1e-4:
                raise RuntimeError(f"rest of {j['nodes'][i].get('name')} differs between body and clip")
        if i not in par:
            break
        i = par[i]
    mesh_node = _skinned_node(j)
    skin = j["skins"][j["nodes"][mesh_node]["skin"]]
    ibm_all = accessor(j, b, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    k_hips = skin["joints"].index(names[hips])
    bind = _rest_glob(j, names[hips], par) @ ibm_all[k_hips]          # the mesh's bind space
    new_ibm = []
    for bone, parent in ((SCAB_BONE, hips), (HILT_BONE, SCAB_BONE)):
        cn = cj["nodes"][cnames[bone]]
        if cj["nodes"][cpar[cnames[bone]]].get("name") != parent:
            raise RuntimeError(f"{bone} is not under {parent} in the clip")
        if bone in names:
            nd = j["nodes"][names[bone]]
        else:
            nd = {"name": bone}
            j["nodes"].append(nd)
            names[bone] = len(j["nodes"]) - 1
            j["nodes"][names[parent]].setdefault("children", []).append(names[bone])
            par[names[bone]] = names[parent]
        for key in ("translation", "rotation", "scale"):
            if key in cn:
                nd[key] = [float(x) for x in cn[key]]
            else:
                nd.pop(key, None)
        if names[bone] not in skin["joints"]:
            skin["joints"].append(names[bone])
            new_ibm.append(np.linalg.inv(_rest_glob(j, names[bone], par)) @ bind)
    if new_ibm:
        ibm = np.concatenate([ibm_all, np.array(new_ibm)]).transpose(0, 2, 1).astype(np.float32).reshape(-1)
        off = len(b) + (-len(b) % 16)
        b.extend(b"\0" * (off - len(b)))
        b.extend(ibm.tobytes())
        j["bufferViews"].append({"buffer": 0, "byteOffset": off, "byteLength": ibm.nbytes})
        j["accessors"].append({"bufferView": len(j["bufferViews"]) - 1, "componentType": 5126,
                               "count": len(skin["joints"]), "type": "MAT4"})
        skin["inverseBindMatrices"] = len(j["accessors"]) - 1
        j["buffers"][0]["byteLength"] = len(b)
    k_scab, k_hilt = skin["joints"].index(names[SCAB_BONE]), skin["joints"].index(names[HILT_BONE])
    prims = j["meshes"][j["nodes"][mesh_node]["mesh"]]["primitives"]
    if len(prims) != 1:
        raise RuntimeError("VatBake reads primitive 0 only; body has %d" % len(prims))
    A = prims[0]["attributes"]
    pos = accessor(j, b, A["POSITION"])
    vs, vh = match_vertices(pos, scab_pts), match_vertices(pos, hilt_pts)
    vs = np.setdiff1d(vs, vh)
    jt, wt = _view(j, b, A["JOINTS_0"]), _view(j, b, A["WEIGHTS_0"])
    if k_hilt > np.iinfo(jt.dtype).max:
        raise RuntimeError("JOINTS_0 type too small for the new joints")
    wa = j["accessors"][A["WEIGHTS_0"]]
    one = np.iinfo(wt.dtype).max if wa.get("normalized") else 1.0
    for v_idx, kj in ((vs, k_scab), (vh, k_hilt)):
        jt[v_idx] = np.array([kj, 0, 0, 0], dtype=jt.dtype)
        wt[v_idx] = np.array([one, 0, 0, 0], dtype=wt.dtype)
        for extra in ("JOINTS_1", "WEIGHTS_1"):
            if extra in A:
                _view(j, b, A[extra])[v_idx] = 0
    write_glb(out_glb, j, b)
    rep.update({"vertices": int(len(pos)), "scabbard_verts": int(len(vs)), "hilt_verts": int(len(vh)),
                "joints": len(skin["joints"]), "scabbard_joint": k_scab, "hilt_joint": k_hilt})
    return rep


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


def skin_check(body_glb, clip_glb, times, anim=None):
    """Skinned vertex positions (gltf axes) of body_glb under clip_glb's channels at the given
    times (s), the way VatBake._frame does it. Returns {t: (V x 3)}."""
    j, b = read_glb(body_glb)
    cj, cb = read_glb(clip_glb)
    names = _names(j)
    par = _parents(j)
    base = [_node_trs(n) for n in j["nodes"]]
    chans = []
    an = cj["animations"][0] if anim is None else next(a for a in cj["animations"] if a.get("name") == anim)
    for ch in an["channels"]:
        nm = cj["nodes"][ch["target"]["node"]].get("name", "")
        if nm not in names or ch["target"]["path"] == "weights":
            continue
        s = an["samplers"][ch["sampler"]]
        chans.append((names[nm], ch["target"]["path"], accessor(cj, cb, s["input"])[:, 0].astype(float),
                      accessor(cj, cb, s["output"]).astype(float), s.get("interpolation", "LINEAR")))
    mesh_node = _skinned_node(j)
    skin = j["skins"][j["nodes"][mesh_node]["skin"]]
    ibm = accessor(j, b, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    A = j["meshes"][j["nodes"][mesh_node]["mesh"]]["primitives"][0]["attributes"]
    pos = accessor(j, b, A["POSITION"]).astype(float)
    jnt = accessor(j, b, A["JOINTS_0"]).astype(int)
    w = accessor(j, b, A["WEIGHTS_0"]).astype(float)
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-8)
    out = {}
    order = sorted(range(len(j["nodes"])), key=lambda i: _depth(i, par))
    for t in times:
        loc = [list(x) for x in base]
        for node, path, tt, vv, interp in chans:
            loc[node][{"translation": 0, "rotation": 1, "scale": 2}[path]] = _sample(tt, vv, interp, path, t)
        g = [None] * len(j["nodes"])
        for i in order:
            m = _trs(*loc[i])
            g[i] = g[par[i]] @ m if i in par else m
        mats = np.stack([g[i] @ ibm[k] for k, i in enumerate(skin["joints"])])
        M = np.einsum("vk,vkab->vab", w, mats[jnt])
        out[t] = np.einsum("vab,vb->va", M[:, :3, :3], pos) + M[:, :3, 3]
    return out


def node_globals(body_glb, clip_glb, t):
    """Global matrices (gltf axes) of every body node at time t under the clip, as VatBake builds them
    (sockets take these). Returns {name: 4x4}."""
    j, _ = read_glb(body_glb)
    cj, cb = read_glb(clip_glb)
    names, par = _names(j), _parents(j)
    loc = [list(_node_trs(n)) for n in j["nodes"]]
    an = cj["animations"][0]
    for ch in an["channels"]:
        nm = cj["nodes"][ch["target"]["node"]].get("name", "")
        if nm not in names or ch["target"]["path"] == "weights":
            continue
        sm = an["samplers"][ch["sampler"]]
        loc[names[nm]][{"translation": 0, "rotation": 1, "scale": 2}[ch["target"]["path"]]] = _sample(
            accessor(cj, cb, sm["input"])[:, 0].astype(float), accessor(cj, cb, sm["output"]).astype(float),
            sm.get("interpolation", "LINEAR"), ch["target"]["path"], t)
    g = {}
    for i in sorted(range(len(j["nodes"])), key=lambda i: _depth(i, par)):
        m = _trs(*loc[i])
        g[i] = g[par[i]] @ m if i in par else m
    return {j["nodes"][i].get("name", ""): m for i, m in g.items()}


def _mat_quat(R):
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


def _decompose(m):
    s = np.linalg.norm(m[:3, :3], axis=0)
    if np.linalg.det(m[:3, :3]) < 0:
        s[0] = -s[0]
    return m[:3, 3].copy(), _mat_quat(m[:3, :3] / s[None, :]), s


def _append(j, b, arr, typ):
    arr = np.ascontiguousarray(arr, np.float32)
    off = len(b) + (-len(b) % 16)
    b.extend(b"\0" * (off - len(b)))
    b.extend(arr.tobytes())
    j["bufferViews"].append({"buffer": 0, "byteOffset": off, "byteLength": arr.nbytes})
    acc = {"bufferView": len(j["bufferViews"]) - 1, "componentType": 5126, "count": int(arr.shape[0]), "type": typ}
    if typ == "SCALAR":
        acc["min"], acc["max"] = [float(arr.min())], [float(arr.max())]
    j["accessors"].append(acc)
    j["buffers"][0]["byteLength"] = len(b)
    return len(j["accessors"]) - 1


def _compact(j, b):
    """Drop buffer data no accessor or image uses any more (after channels were rewritten or dropped)."""
    used = set()
    for m in j.get("meshes", []):
        for pr in m["primitives"]:
            used.update(pr["attributes"].values())
            if "indices" in pr:
                used.add(pr["indices"])
            for tg in pr.get("targets", []):
                used.update(tg.values())
    for sk in j.get("skins", []):
        if "inverseBindMatrices" in sk:
            used.add(sk["inverseBindMatrices"])
    for an in j.get("animations", []):
        for sm in an["samplers"]:
            used.update((sm["input"], sm["output"]))
    acc_map, accs = {}, []
    for i in sorted(used):
        acc_map[i] = len(accs)
        accs.append(dict(j["accessors"][i]))
    views = {a["bufferView"] for a in accs if "bufferView" in a}
    views |= {im["bufferView"] for im in j.get("images", []) if "bufferView" in im}
    view_map, bvs, nb = {}, [], bytearray()
    for v in sorted(views):
        bv = dict(j["bufferViews"][v])
        o = bv.get("byteOffset", 0)
        data = b[o:o + bv["byteLength"]]
        nb.extend(b"\0" * (-len(nb) % 16))
        bv["byteOffset"] = len(nb)
        nb.extend(data)
        view_map[v] = len(bvs)
        bvs.append(bv)
    for a in accs:
        if "bufferView" in a:
            a["bufferView"] = view_map[a["bufferView"]]
    for im in j.get("images", []):
        if "bufferView" in im:
            im["bufferView"] = view_map[im["bufferView"]]
    for m in j.get("meshes", []):
        for pr in m["primitives"]:
            pr["attributes"] = {k: acc_map[v] for k, v in pr["attributes"].items()}
            if "indices" in pr:
                pr["indices"] = acc_map[pr["indices"]]
            pr["targets"] = [{k: acc_map[v] for k, v in tg.items()} for tg in pr.get("targets", [])] or None
            if pr["targets"] is None:
                del pr["targets"]
    for sk in j.get("skins", []):
        if "inverseBindMatrices" in sk:
            sk["inverseBindMatrices"] = acc_map[sk["inverseBindMatrices"]]
    for an in j.get("animations", []):
        for sm in an["samplers"]:
            sm["input"], sm["output"] = acc_map[sm["input"]], acc_map[sm["output"]]
    j["accessors"], j["bufferViews"] = accs, bvs
    j["buffers"][0]["byteLength"] = len(nb)
    return nb


def to_body_frames(clip_glb, body_glb, out_glb, keep=None):
    """Blender's glTF import with bone_heuristic="FORTUNE" turns some bones (Hips, Spine2, Neck, Head,
    the hands) to its own axes, and the export writes the clip's nodes and channels in those axes. VatBake
    multiplies the clip's globals by body.glb's inverse binds, made in the original axes, so such a clip
    bakes those bones turned. This rewrites the clip in the body's bone axes: every node's local
    D(parent)^-1 @ M @ D(node), D = Blender rest global^-1 @ body rest global (identity for bones the
    body has not got). The skinned result (global x inverse bind) is the same as in Blender.
    keep: name of the clip's own animation. Blender also exports the action that came with body.glb
    ("Animation", 2.5 s) and puts it first, and VatBake bakes animation 0, so every other is dropped.
    Returns the largest bone turn fixed, in degrees."""
    j, b = read_glb(clip_glb)
    if keep is not None:
        mine = [a for a in j.get("animations", []) if a.get("name") == keep]
        if len(mine) != 1:
            raise RuntimeError(f"{clip_glb}: no single animation named {keep}")
        j["animations"] = mine
    bj, _ = read_glb(body_glb)
    names, bnames = _names(j), _names(bj)
    par, bpar = _parents(j), _parents(bj)
    D = {}
    for nm, i in names.items():
        if nm in bnames:
            D[i] = np.linalg.inv(_rest_glob(j, i, par)) @ _rest_glob(bj, bnames[nm], bpar)
        else:
            D[i] = np.eye(4)
    turn = max(np.degrees(np.arccos(np.clip((np.trace(d[:3, :3]) - 1) / 2, -1, 1))) for d in D.values())

    def conv(i, m):
        dp = D[par[i]] if i in par else np.eye(4)
        return np.linalg.inv(dp) @ m @ D[i]

    new_static = {}
    for i, n in enumerate(j["nodes"]):
        if "mesh" in n or "camera" in n:
            continue
        new_static[i] = _decompose(conv(i, _trs(*_node_trs(n))))
    for an in j.get("animations", []):
        by_node = {}
        for ch in an["channels"]:
            by_node.setdefault(ch["target"]["node"], {})[ch["target"]["path"]] = an["samplers"][ch["sampler"]]
        for i, paths in by_node.items():
            st = _node_trs(j["nodes"][i])
            src = {p: (accessor(j, b, sm["input"])[:, 0].astype(float), accessor(j, b, sm["output"]).astype(float),
                       sm.get("interpolation", "LINEAR")) for p, sm in paths.items() if p != "weights"}
            if any(v[2] == "CUBICSPLINE" for v in src.values()):
                raise RuntimeError("cubic-spline channels are not handled")
            tt = np.unique(np.concatenate([v[0] for v in src.values()]))
            out = {"translation": [], "rotation": [], "scale": []}
            prev = None
            for t in tt:
                loc = [(_sample(*src[p][:2], src[p][2], p, t) if p in src else st[k])
                       for k, p in enumerate(("translation", "rotation", "scale"))]
                tr, q, sc = _decompose(conv(i, _trs(*loc)))
                if prev is not None and q @ prev < 0:
                    q = -q
                prev = q
                out["translation"].append(tr)
                out["rotation"].append(q)
                out["scale"].append(sc)
            inp = _append(j, b, tt[:, None], "SCALAR")
            for p in ("translation", "rotation", "scale"):
                arr = np.array(out[p])
                if p not in paths:
                    if np.abs(arr - new_static[i][("translation", "rotation", "scale").index(p)]).max() < 1e-6:
                        continue
                    an["samplers"].append({"input": inp, "output": 0, "interpolation": "LINEAR"})
                    an["channels"].append({"sampler": len(an["samplers"]) - 1, "target": {"node": i, "path": p}})
                    paths[p] = an["samplers"][-1]
                sm = paths[p]
                sm["input"] = inp
                sm["output"] = _append(j, b, arr, "VEC4" if p == "rotation" else "VEC3")
                sm["interpolation"] = "LINEAR"
    for i, (tr, q, sc) in new_static.items():
        n = j["nodes"][i]
        n["translation"], n["rotation"], n["scale"] = [float(x) for x in tr], [float(x) for x in q], [float(x) for x in sc]
    write_glb(out_glb, j, _compact(j, b))
    return float(turn)


def _depth(i, par):
    d = 0
    while i in par:
        i = par[i]
        d += 1
    return d
