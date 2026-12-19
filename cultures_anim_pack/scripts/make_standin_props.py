"""Stand-in prop models for the culture clips' checks (Cascadeur Lite 0.52): props/*.glb.

The game's own models for these items (models/equipments/prop_04, prop_07, prop_08, shield_gaul,
shield_iberian, tool_longsword_gaul, tool_bow, tool_sling, tool_knife) are not in the repository
(models/ is not under git), so the clips are checked against these: the same kind of thing, built
the way the game's models are (upright, base at y = 0, X across, Y up, Z out of the face; a blade
flat along X with its point up), in real size, so props.gd's formula (len, grip, thick, axes, at)
places them where it places the real ones. Rings every few centimetres so a check that samples the
vertices sees the whole length or face.

The clips themselves do not depend on these files: the game attaches its own models by props.gd.
Run the pack's checks again against the real files (CULTURES_PROPS=<models/equipments>) to be sure.

    python make_standin_props.py   -> ../props/*.glb
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "hastatus_anim_pack", "scripts"))
from make_pilum_prop import write_glb, normals  # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "props")
WOOD = (0.55, 0.38, 0.22, 1.0)
IRON = (0.32, 0.32, 0.34, 1.0)
BRONZE = (0.62, 0.45, 0.20, 1.0)
LEATHER = (0.45, 0.33, 0.22, 1.0)
PAINT = (0.25, 0.35, 0.22, 1.0)


class Mesh:
    def __init__(self):
        self.V, self.C, self.T = [], [], []

    def grid(self, P, col, close_u=False):
        """P: (nu, nv, 3) points, joined into quads; close_u: the u direction wraps round."""
        nu, nv = P.shape[:2]
        base = len(self.V)
        for i in range(nu):
            for j in range(nv):
                self.V.append(P[i, j])
                self.C.append(col)
        for i in range(nu if close_u else nu - 1):
            i2 = (i + 1) % nu
            for j in range(nv - 1):
                a, b, c, d = base + i * nv + j, base + i2 * nv + j, base + i2 * nv + j + 1, base + i * nv + j + 1
                self.T += [(a, b, c), (a, c, d)]

    def tube(self, sections, sides, col, rot=0.0, center=lambda y: (0.0, 0.0), scale_x=1.0):
        """sections [(y, r)]: rings round the y axis (an ellipse when scale_x != 1)."""
        a = rot + np.arange(sides) * 2 * math.pi / sides
        P = np.zeros((sides, len(sections), 3))
        for j, (y, r) in enumerate(sections):
            cx, cz = center(y)
            P[:, j, 0] = cx + scale_x * r * np.cos(a)
            P[:, j, 1] = y
            P[:, j, 2] = cz + r * np.sin(a)
        self.grid(P, col, close_u=True)

    def save(self, name, label):
        V, C, T = np.array(self.V, np.float32), np.array(self.C, np.float32), np.array(self.T, np.uint32)
        path = os.path.join(OUT, name)
        write_glb(path, V, normals(V, T), C, T)
        print(f"{name}: {label}, {len(V)} verts, size {np.round(V.max(0) - V.min(0), 3).tolist()}")


def blade(m, y0, y1, half_w, half_t, col, bend=lambda u: 0.0, n=None):
    """A flat blade, edges along ±X, its point at y1: a lozenge section, width by half_w(u)."""
    n = n or max(4, int((y1 - y0) / 0.02))
    secs = []
    for k in range(n + 1):
        u = k / float(n)
        secs.append((y0 + u * (y1 - y0), u))
    P = np.zeros((4, len(secs), 3))
    for j, (y, u) in enumerate(secs):
        w, t, b = half_w(u), half_t(u), bend(u)
        P[:, j] = [(b + w, y, 0.0), (b, y, t), (b - w, y, 0.0), (b, y, -t)]
    m.grid(P, col, close_u=True)


def spear():
    """prop_04 (hasta / spear, len 2.4): iron butt spike, ash shaft, leaf-shaped head 26 cm."""
    m = Mesh()
    m.tube([(0.0, 0.003), (0.08, 0.013)], 8, IRON)
    m.tube([(0.08 + k * 0.04, 0.0135) for k in range(52)], 8, WOOD)            # 0.08 .. 2.12
    m.tube([(2.12, 0.012), (2.16, 0.011)], 8, IRON)                               # socket
    blade(m, 2.14, 2.40, lambda u: 0.026 * math.sin(math.pi * min(1.0, 0.15 + 0.85 * u)) + 0.002,
          lambda u: 0.006 * (1 - u) + 0.0008, IRON)
    m.save("spear.glb", "spear stand-in (prop_04)")


def bowl_shield(name, label, w, h, depth, rim, face, umbo=0.0, rib=False):
    """A shield, face to +Z: an outer and an inner skin (1.2 cm apart) closed at the rim.
    Round when w == h (the aspis: a dish with a flat rim), else an oval (curved across like a board)."""
    m = Mesh()
    nu, nv = 48, 16
    a = np.arange(nu) * 2 * math.pi / nu
    P = np.zeros((nu, nv, 3))
    Q = np.zeros((nu, nv, 3))
    for j in range(nv):
        s = 1.0 - j / float(nv - 1)                     # 1 at the rim, 0 at the centre
        x, y = 0.5 * w * s * np.cos(a), 0.5 * h * s * np.sin(a)
        if w == h:                                      # dish: flat rim, then the bowl rises
            r = s * 0.5 * w
            rr = 0.5 * w - rim
            z = depth * max(0.0, 1 - (r / rr) ** 2) ** 0.7 * np.ones_like(a)
        else:                                           # an oval board, bent round the vertical axis
            z = depth * (1 - (2 * x / w) ** 2)
        if umbo and s < 0.2:
            z = z + umbo * (1 - s / 0.2)
        if rib:
            z = z + 0.012 * np.exp(-(x / 0.03) ** 2)
        P[:, j] = np.stack([x, y + 0.5 * h, z], 1)
        Q[:, j] = np.stack([x, y + 0.5 * h, z - 0.012], 1)
    m.grid(P, face, close_u=True)
    m.grid(Q[:, ::-1], LEATHER, close_u=True)
    m.grid(np.stack([P[:, 0], Q[:, 0]], 1), BRONZE if w == h else LEATHER, close_u=True)
    m.save(name, label)


def longsword():
    """tool_longsword_gaul (len 0.97, grip 0.1): La Tene sword, parallel edges, rounded point,
    bell guard, no cross."""
    m = Mesh()
    m.tube([(0.0, 0.018), (0.02, 0.02), (0.03, 0.012)], 8, IRON)                    # pommel
    m.tube([(0.03 + k * 0.02, 0.0135) for k in range(6)], 8, LEATHER)              # grip 0.03 .. 0.13
    m.tube([(0.13, 0.016), (0.16, 0.03)], 8, IRON, scale_x=1.4)                     # bell guard
    blade(m, 0.16, 0.97, lambda u: 0.024 if u < 0.92 else 0.024 * math.cos((u - 0.92) / 0.08 * math.pi / 2) + 0.002,
          lambda u: 0.0035, IRON)
    m.save("tool_longsword_gaul.glb", "Gaulish longsword stand-in")


def falcata():
    """prop_07 (falcata, len 0.65, grip 0.12): hooked hilt, the blade curved forward and widest
    near the point, single-edged."""
    m = Mesh()
    m.tube([(0.0, 0.016), (0.02, 0.018), (0.03, 0.012)], 8, IRON, center=lambda y: (-0.025 * (1 - y / 0.03), 0.0))
    m.tube([(0.03 + k * 0.02, 0.013) for k in range(5)], 8, WOOD)                # 0.03 .. 0.11
    m.tube([(0.11, 0.015), (0.13, 0.02)], 8, IRON, scale_x=1.3)
    blade(m, 0.13, 0.65, lambda u: 0.020 + 0.012 * math.sin(math.pi * min(1.0, u * 1.15)) if u < 0.9
          else (0.032 * (1 - u) / 0.1 + 0.002), lambda u: 0.004, IRON,
          bend=lambda u: 0.035 * math.sin(math.pi * u) - 0.02 * u)
    m.save("falcata.glb", "falcata stand-in (prop_07)")


def knife():
    """tool_knife (len 0.26, grip 0.2)."""
    m = Mesh()
    m.tube([(0.0 + k * 0.025, 0.012) for k in range(5)], 8, WOOD)
    blade(m, 0.10, 0.26, lambda u: 0.016 * (1 - u) + 0.002, lambda u: 0.003, IRON)
    m.save("tool_knife.glb", "knife stand-in")


def bow():
    """tool_bow (len 1.15, grip 0.5, grip_x -0.15): the stave bent as an arc in X-Y, the grip at its
    back (x = -0.15), the tips forward (x = 0)."""
    m = Mesh()
    secs = []
    for k in range(47):
        y = k * 1.15 / 46
        u = (y - 0.575) / 0.575
        secs.append((y, 0.011 if abs(u) < 0.15 else 0.011 - 0.006 * abs(u)))
    m.tube(secs, 6, WOOD, center=lambda y: (-0.15 * (1 - ((y - 0.575) / 0.575) ** 2), 0.0))
    m.save("tool_bow.glb", "bow stand-in")


def sling():
    """tool_sling (len 0.52, grip 0.97, BLADE_DOWN): two cords from the fist, the pouch with a
    stone at the bottom."""
    m = Mesh()
    for x in (-0.012, 0.012):
        m.tube([(0.06 + k * 0.023, 0.003) for k in range(21)], 5, LEATHER, center=lambda y, x=x: (x, 0.0))
    m.tube([(0.0, 0.004), (0.015, 0.024), (0.045, 0.026), (0.065, 0.006)], 8, LEATHER)
    m.save("tool_sling.glb", "sling stand-in")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    spear()
    bowl_shield("aspis.glb", "aspis stand-in (prop_08, round, dished, flat rim)", 0.9, 0.9, 0.11, 0.045, BRONZE, umbo=0.0)
    bowl_shield("shield_gaul.glb", "thureos stand-in (shield_gaul: long oval, spina, umbo)", 0.62, 1.15, 0.05, 0, PAINT,
                umbo=0.04, rib=True)
    bowl_shield("shield_iberian.glb", "Iberian oval stand-in (shield_iberian)", 0.64, 1.0, 0.05, 0, LEATHER,
                umbo=0.04, rib=True)
    longsword()
    falcata()
    knife()
    bow()
    sling()
