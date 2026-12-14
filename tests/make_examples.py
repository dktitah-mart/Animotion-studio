"""Build the example pose library and a gladius-thrust clip from the
storyboard stick figures (storyboard/draw_storyboard.py).

    python tests/make_examples.py
"""
import importlib.util
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "cascadeur_lite"))
from core import animjson as aj  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "sb", os.path.join(ROOT, "storyboard", "draw_storyboard.py"))
sb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sb)

LAT = {"hips": 0.0, "chest": 0.0, "foot_L": 0.1, "foot_R": -0.1,
       "hand_L": 0.12, "hand_R": -0.18}
POLE_LAT = {"leg_L": 0.1, "leg_R": -0.1, "arm_L": 0.28, "arm_R": -0.28}
LEG = sb.L["thigh"] + sb.L["shin"]


def to3(pt, lat, x0=0.0):
    # storyboard: x forward, y up  ->  Blender: forward is -Y, up is Z
    return [round(lat, 4), round(-(pt[0] - x0), 4), round(pt[1], 4)]


def pose3d(key, recentre=True, x=None):
    p = dict(sb.POSES[key])
    p.pop("hip", None)
    if x is not None:
        p["x"] = x
    o = sb.solve(p)
    x0 = o["hip"][0] if recentre else 0.0
    chest = (o["hip"][0] + .6 * (o["sh"][0] - o["hip"][0]),
             o["hip"][1] + .6 * (o["sh"][1] - o["hip"][1]))
    pts = {"hips": o["hip"], "chest": chest, "hand_L": o["handL"], "hand_R": o["handR"],
           "foot_L": o["ankL"], "foot_R": o["ankR"]}
    poles = {"leg_L": o["kneeL"], "leg_R": o["kneeR"], "arm_L": o["elL"], "arm_R": o["elR"]}
    return {"p": {n: to3(v, LAT[n], x0) for n, v in pts.items()},
            "pole": {n: to3(v, POLE_LAT[n], x0) for n, v in poles.items()}}


NAMES = {"1a": "guard", "1b": "guard_step", "2a": "bash_coil", "2b": "shield_bash",
         "3b": "thrust_extended", "4a": "hit_chest", "4b": "stagger_back",
         "5a": "jump_pushoff", "5b": "jump_apex_overhead", "5c": "land_strike",
         "6a": "knocked_back"}

lib = {"format": aj.POSES_FORMAT, "version": 1, "units": "m", "up": "Z", "forward": "-Y",
       "leg_length": LEG,
       "note": "root space: origin on the ground under the hips, character faces -Y",
       "poses": {name: pose3d(k) for k, name in NAMES.items()}}
aj.dump(lib, os.path.join(ROOT, "cascadeur_lite", "examples", "poses_legionary.json"))

# Gladius thrust: guard -> lunge thrust (impact) -> recover.
k1 = pose3d("3a", recentre=False, x=0.0)
k2 = pose3d("3b", recentre=False, x=0.3)
k3 = pose3d("3c", recentre=False, x=0.05)
# One stance for the whole clip: back foot planted from the lunge pose,
# front foot steps from the guard spot to the lunge spot and stays.
back_foot = list(k2["p"]["foot_R"])
k1["p"]["foot_R"] = k3["p"]["foot_R"] = back_foot
k3["p"]["foot_L"] = list(k2["p"]["foot_L"])
k1["p"]["foot_L"][1] = round(back_foot[1] - 0.45, 4)      # guard: shorter stance
for k in (k1, k2, k3):
    for f in ("foot_L", "foot_R"):
        k["p"][f][2] = 0.04                               # planted feet on the ground
    # hips sit between the feet, low enough that both legs reach
    ys = [k["p"]["foot_L"][1], k["p"]["foot_R"][1]]
    k["p"]["hips"][1] = round(min(max(k["p"]["hips"][1], min(ys) + 0.15), max(ys) - 0.15), 4)
    for _ in range(50):
        far = max(math.dist([k["p"]["hips"][0] + LAT[f], k["p"]["hips"][1], k["p"]["hips"][2]],
                            k["p"][f]) for f in ("foot_L", "foot_R"))
        if far <= 0.97 * LEG:
            break
        k["p"]["hips"][2] = round(k["p"]["hips"][2] - 0.01, 4)
doc = aj.new_doc(fps=30, frame_range=(1, 30), leg_length=LEG, name="gladius_thrust")
doc["keys"] = [
    dict(frame=1, label="guard", interp="smooth", **k1),
    dict(frame=11, label="thrust", interp="smooth", **k2),
    dict(frame=30, label="recover", interp="smooth", **k3),
]
doc["contacts"] = {"foot_R": [[1, 30]], "foot_L": [[1, 3], [11, 30]]}
doc["events"] = [{"frame": 11, "type": "impact", "point": "hand_R",
                  "target": "enemy:belly", "hitstop": 2}]
doc["props"] = {"weapon": {"hand": "R", "mass": 1.0}, "shield": {"hand": "L", "mass": 8.0}}
assert not aj.validate(doc), aj.validate(doc)
aj.dump(doc, os.path.join(ROOT, "cascadeur_lite", "examples", "gladius_thrust.json"))
print("poses:", len(lib["poses"]), "| thrust keys:", len(doc["keys"]))
