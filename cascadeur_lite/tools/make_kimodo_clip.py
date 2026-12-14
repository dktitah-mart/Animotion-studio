"""Write a Kimodo-style test clip: SOMA somaskel77 BVH + NPZ, numpy only.

Follows Kimodo's BVH writer (kimodo.exports.bvh): a "Root" wrapper joint
above "Hips", position + ZYX rotation channels on Root and Hips, ZYX
rotations on every other joint, centimetres, Y-up, no End Sites, frame
time 1/fps. The NPZ carries foot_contacts [T, 4] (L heel, L toe, R heel,
R toe) like Kimodo's own NPZ.

The motion is a hand-keyed-looking jump: feet skate 2.5 cm while
standing, and the jump floats 55 cm high in 16 frames (too high for that
air time).

    python tests/make_kimodo_clip.py [out_dir]
"""
import math
import os
import sys

import numpy as np

FPS = 30
T = 70
TAKEOFF, LANDING = 19, 35          # 0-based frame indices

# name, parent, offset (cm, Y-up, character faces +Z, left = +X)
J = [("Hips", None, (0, 95, 0)),
     ("Spine1", "Hips", (0, 10, 0)), ("Spine2", "Spine1", (0, 10, 0)),
     ("Chest", "Spine2", (0, 10, 0)), ("Neck1", "Chest", (0, 18, 0)),
     ("Neck2", "Neck1", (0, 5, 0)), ("Head", "Neck2", (0, 8, 0)),
     ("HeadEnd", "Head", (0, 18, 0)), ("Jaw", "Head", (0, 2, 5)),
     ("LeftEye", "Head", (3, 8, 8)), ("RightEye", "Head", (-3, 8, 8))]
for side, sx in (("Left", 1), ("Right", -1)):
    J += [(f"{side}Shoulder", "Chest", (sx * 4, 15, 0)),
          (f"{side}Arm", f"{side}Shoulder", (sx * 12, 0, 0)),
          (f"{side}ForeArm", f"{side}Arm", (sx * 28, 0, 0)),
          (f"{side}Hand", f"{side}ForeArm", (sx * 25, 0, 0))]
    J += [(f"{side}HandThumb1", f"{side}Hand", (sx * 2, 0, 3)),
          (f"{side}HandThumb2", f"{side}HandThumb1", (sx * 3, 0, 1)),
          (f"{side}HandThumb3", f"{side}HandThumb2", (sx * 3, 0, 0)),
          (f"{side}HandThumbEnd", f"{side}HandThumb3", (sx * 2, 0, 0))]
    for k, finger in enumerate(("Index", "Middle", "Ring", "Pinky")):
        z = 2.5 - 1.6 * k
        J += [(f"{side}Hand{finger}1", f"{side}Hand", (sx * 8, 0, z))]
        for n in (2, 3, 4):
            J += [(f"{side}Hand{finger}{n}", f"{side}Hand{finger}{n - 1}", (sx * 2.5, 0, 0))]
        J += [(f"{side}Hand{finger}End", f"{side}Hand{finger}4", (sx * 1.5, 0, 0))]
for side, sx in (("Left", 1), ("Right", -1)):
    J += [(f"{side}Leg", "Hips", (sx * 9, -5, 0)),
          (f"{side}Shin", f"{side}Leg", (0, -42, 0)),
          (f"{side}Foot", f"{side}Shin", (0, -42, 0)),
          (f"{side}ToeBase", f"{side}Foot", (0, -6, 12)),
          (f"{side}ToeEnd", f"{side}ToeBase", (0, 0, 6))]
assert len(J) == 77, len(J)
L1 = L2 = 42.0
ANKLE_Y = 95 - 5 - 84   # 6 cm


def hips_y(f):
    f1 = f + 1                       # same curve as the Mixamo demo, in cm
    if f <= TAKEOFF:
        if f1 <= 12:
            return 95 * (1.0 - 0.14 * math.sin(0.5 * math.pi * (f1 - 1) / 11))
        return 95 * (0.86 + 0.14 * (f1 - 12) / (TAKEOFF + 1 - 12))
    if f < LANDING:
        s = (f - TAKEOFF) / (LANDING - TAKEOFF)
        return 95 + 55 * math.sin(math.pi * s)
    if f1 <= 44:
        return 95 * (1.0 - 0.15 * math.sin(math.pi * (f1 - LANDING - 1) / 16))
    return 95 * min(1.0, 0.85 + 0.15 * (f1 - 44) / 8)


def hips_z(f):
    if f <= TAKEOFF:
        return 0.0
    if f >= LANDING:
        return 80.0
    return 80.0 * (f - TAKEOFF) / (LANDING - TAKEOFF)


def leg_angles(hip, ankle):
    """Planar two-bone IK about X; knee forward. Returns thigh, knee,
    foot local X rotations in degrees (foot kept flat)."""
    dy, dz = ankle[1] - hip[1], ankle[2] - hip[2]
    D = min(math.hypot(dy, dz), L1 + L2 - 1e-4)
    alpha = math.atan2(-dz, -dy)
    beta = math.acos(max(-1.0, min(1.0, (L1 * L1 + D * D - L2 * L2) / (2 * L1 * D))))
    t1 = alpha - beta                      # thigh, negative = forward
    ky, kz = hip[1] - L1 * math.cos(t1), hip[2] - L1 * math.sin(t1)
    t2g = math.atan2(-(ankle[2] - kz), -(ankle[1] - ky))
    return math.degrees(t1), math.degrees(t2g - t1), math.degrees(-t2g)


def motion():
    rows, contact = [], np.zeros((T, 4))
    names = [j[0] for j in J]
    for f in range(T):
        hy, hz = hips_y(f), hips_z(f)
        rot = {n: (0.0, 0.0, 0.0) for n in names}      # (Z, Y, X) degrees
        air = TAKEOFF < f < LANDING
        for side, sx, col in (("Left", 1, 0), ("Right", -1, 2)):
            hip = (sx * 9, hy - 5, hz)
            if air:
                ankle = (sx * 9, hip[1] - 72, hz - 10)
            else:
                z0 = 0.0 if f <= TAKEOFF else 80.0
                slide = 2.5 * math.sin(0.9 * (f + 1) + (0 if sx > 0 else 1.3))
                ankle = (sx * 9, ANKLE_Y, z0 + slide)
                contact[f, col:col + 2] = 1
            a, b, c = leg_angles(hip, ankle)
            rot[f"{side}Leg"] = (0, 0, a)
            rot[f"{side}Shin"] = (0, 0, b)
            rot[f"{side}Foot"] = (0, 0, c)
        vals = [0, 0, 0, 0, 0, 0, 0, hy, hz, 0, 0, 0]    # Root, Hips
        for n in names[1:]:
            vals += rot[n]
        rows.append(vals)
    return rows, contact


def write_bvh(path, rows):
    kids = {}
    for n, p, _ in J:
        kids.setdefault(p, []).append(n)
    off = {n: o for n, _, o in J}
    out = ["HIERARCHY", "ROOT Root", "{", "\tOFFSET 0.000000 0.000000 0.000000",
           "\tCHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation"]

    def emit(n, depth):
        t = "\t" * depth
        out.append(f"{t}JOINT {n}")
        out.append(t + "{")
        out.append(t + "\tOFFSET " + " ".join(f"{v:.6f}" for v in off[n]))
        if n == "Hips":
            out.append(t + "\tCHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation")
        else:
            out.append(t + "\tCHANNELS 3 Zrotation Yrotation Xrotation")
        for k in kids.get(n, []):
            emit(k, depth + 1)
        out.append(t + "}")

    emit("Hips", 1)
    out += ["}", "MOTION", f"Frames: {len(rows)}", f"Frame Time: {1.0 / FPS:.6f}"]
    out += [" ".join(f"{v:.6f}" for v in r) for r in rows]
    with open(path, "w") as fh:
        fh.write("\n".join(out) + "\n")


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rows, contact = motion()
    bvh = os.path.join(out_dir, "kimodo_jump.bvh")
    write_bvh(bvh, rows)
    np.savez(os.path.join(out_dir, "kimodo_jump.npz"), foot_contacts=contact,
             posed_joints=np.zeros((T, 77, 3)), root_positions=np.zeros((T, 3)))
    return bvh


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    print(main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "out")))
