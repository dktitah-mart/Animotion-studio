"""The heavy pilum as a prop model (Cascadeur Lite 0.48): props/prop_pilum_heavy.glb.

Like every model in the game's models/equipments/: standing upright, butt at y = 0, point up, real size
(2.0 m), so props.gd's formula scales it by 1. Parts (Polybius' heavy pilum):
  0.00-0.06  iron butt spike
  0.06-1.22  ash shaft, 2.5 cm
  1.22-1.40  the square wooden block the shank is riveted into (3.6 cm), a collar ring on top
  1.40-1.955 iron shank, square 9 mm
  1.955-2.0  pyramidal point (16 mm)
The iron (shank and point) is 0.6 m. Rings every 4 cm along the shaft so a check that samples the
model's vertices sees the whole length. One mesh, one primitive, vertex colours (wood, iron).

    python make_pilum_prop.py   -> ../props/prop_pilum_heavy.glb
"""
import json
import math
import os
import struct

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "props", "prop_pilum_heavy.glb")
WOOD = (0.55, 0.38, 0.22, 1.0)
IRON = (0.32, 0.32, 0.34, 1.0)


def ring(y, r, sides, rot=0.0):
    a = rot + np.arange(sides) * 2 * math.pi / sides
    return np.stack([r * np.cos(a), np.full(sides, y), r * np.sin(a)], 1)


def build():
    V, C, T = [], [], []

    def tube(sections, sides, col, rot=0.0, cap_lo=True, cap_hi=True):
        """sections: [(y, r)], one ring each, joined into a closed tube."""
        base = len(V)
        for y, r in sections:
            for p in ring(y, r, sides, rot):
                V.append(p)
                C.append(col)
        for i in range(len(sections) - 1):
            a, b = base + i * sides, base + (i + 1) * sides
            for j in range(sides):
                j2 = (j + 1) % sides
                T.append((a + j, b + j, b + j2))
                T.append((a + j, b + j2, a + j2))
        for cap, i0, flip in ((cap_lo, 0, True), (cap_hi, len(sections) - 1, False)):
            if not cap:
                continue
            y, r = sections[i0]
            c = len(V)
            V.append(np.array([0.0, y, 0.0]))
            C.append(col)
            a = base + i0 * sides
            for j in range(sides):
                j2 = (j + 1) % sides
                T.append((c, a + j2, a + j) if not flip else (c, a + j, a + j2))

    sq = math.pi / 4          # square sections: 4 sides turned 45 deg, r = half-diagonal
    tube([(0.0, 0.003), (0.06, 0.013)], 8, IRON)
    shaft = [(0.06 + k * 0.04, 0.0125 + 0.0015 * k / 29) for k in range(30)]   # 0.06 .. 1.22
    tube(shaft, 8, WOOD)
    blk = 0.018 * math.sqrt(2)
    tube([(1.22, 0.014), (1.25, blk)] + [(1.25 + k * 0.03, blk) for k in range(1, 6)], 4, WOOD, rot=sq)
    tube([(1.39, 0.022), (1.40, 0.022)], 8, IRON)
    shank = 0.0045 * math.sqrt(2)
    tube([(1.40 + k * 0.0555, shank) for k in range(11)], 4, IRON, rot=sq)     # 1.40 .. 1.955
    tube([(1.955, 0.008 * math.sqrt(2)), (2.0, 0.0002)], 4, IRON, rot=sq, cap_hi=False)
    return np.array(V, np.float32), np.array(C, np.float32), np.array(T, np.uint32)


def normals(V, T):
    N = np.zeros_like(V)
    f = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    for k in range(3):
        np.add.at(N, T[:, k], f)
    n = np.linalg.norm(N, axis=1, keepdims=True)
    return (N / np.maximum(n, 1e-9)).astype(np.float32)


def write_glb(path, V, N, Cl, T):
    blobs, views, accs = [], [], []

    def add(arr, target, comp, typ, minmax=False):
        off = sum(len(b) for b in blobs)
        data = arr.tobytes()
        blobs.append(data + b"\0" * ((4 - len(data) % 4) % 4))
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(data), "target": target})
        a = {"bufferView": len(views) - 1, "componentType": comp, "count": len(arr), "type": typ}
        if minmax:
            a["min"], a["max"] = arr.min(0).tolist(), arr.max(0).tolist()
        accs.append(a)
        return len(accs) - 1
    ip = add(V, 34962, 5126, "VEC3", True)
    inn = add(N, 34962, 5126, "VEC3")
    ic = add(Cl, 34962, 5126, "VEC4")
    ii = add(T.reshape(-1), 34963, 5125, "SCALAR")
    bin_ = b"".join(blobs)
    j = {"asset": {"version": "2.0", "generator": "cascadeur-lite make_pilum_prop.py"},
         "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "pilum_heavy"}],
         "meshes": [{"name": "pilum_heavy", "primitives": [{"attributes": {"POSITION": ip, "NORMAL": inn, "COLOR_0": ic},
                                                             "indices": ii, "material": 0}]}],
         "materials": [{"name": "pilum", "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.3,
                                                                  "roughnessFactor": 0.7}}],
         "buffers": [{"byteLength": len(bin_)}], "bufferViews": views, "accessors": accs}
    js = json.dumps(j, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(bin_)))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        fh.write(struct.pack("<II", len(bin_), 0x004E4942) + bin_)


if __name__ == "__main__":
    V, Cl, T = build()
    write_glb(OUT, V, normals(V, T), Cl, T)
    print(OUT, len(V), "verts", len(T), "tris", "y", float(V[:, 1].min()), float(V[:, 1].max()))
