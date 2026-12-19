"""0.45: the Roman pose library (cascadeur_lite/poses/roman/*.json) and its carriage block.

Run with any python that has numpy (Blender's bpy is not needed):
    python build_pose_library.py

Sources (all on game_body/body.glb, glTF space):
- reen_guard_k : frame 0 of clips_glb/guard.glb, i.e. Vladimir's reenactment guard
                 reco_guard_ref/reen_guard_k.glb taken over frame by frame in 0.44 (lifted onto the
                 sole floor by the pack's 1 mm rule). Every combat clip starts and ends on it.
- relaxed      : clips_glb/march_stop_draw.glb frame 74 (1-based), after the halt and before the
                 right hand goes to the hilt: both feet planted, gladius sheathed on the right hip,
                 scutum hanging in the left fist. Hips put over the spot in the line.
- march_carry  : relaxed legs and hips, upper body (spine, head, arms, shield fist) of the march
                 walk walk_march_inplace.glb at its passing frame 10: the carriage the march loops
                 start from.
- pila_carry   : march_carry with the right fist closed (fingers of the guard's sword fist) round
                 two pila held upright at the right side, point up and 10 deg forward.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.abspath(os.path.join(HERE, ".."))
REPO = os.path.abspath(os.path.join(PACK, ".."))
sys.path.insert(0, REPO)
from cascadeur_lite import gamepack as gp           # noqa: E402
from cascadeur_lite import poses                    # noqa: E402

BODY = os.path.join(PACK, "game_body", "body.glb")
CL = lambda n: os.path.join(PACK, "clips_glb", n + ".glb")
B = gp.Body(BODY)
LIM = gp.Limits(B)
FOOT = gp._foot_mask(B)
SPOT = (-0.002, 0.007)          # the guard's hips x/z: the soldier's spot in the line


def sole(P):
    return float(B.skin(poses.globals_of(B, poses.locals_of(B, P)), FOOT)[:, 1].min())


def to_floor(P, target=gp.FLOOR + 0.001):
    """Lift or lower the whole pose so the lower sole is 1 mm over the game's floor."""
    dy = target - sole(P)
    loc = poses.locals_of(B, P)
    i = B.names["Hips"]
    g = poses.globals_of(B, loc)
    pg = g[B.par[i]] if i in B.par else np.eye(4)
    want = g[i][:3, 3] + np.array([0.0, dy, 0.0])
    loc[i][0] = (np.linalg.inv(pg) @ np.append(want, 1.0))[:3]
    P = dict(P)
    P["bones"] = poses.from_locals(B, loc)
    return P, dy


def over_limits(P):
    loc = poses.locals_of(B, P)
    return {n: round(LIM.excess(n, loc[B.names[n]][1]), 1) for n in LIM.J if LIM.excess(n, loc[B.names[n]][1]) > 1.0}


UPPER = [n for n in poses.joints(B) if n not in B.descendants("LeftUpLeg") | B.descendants("RightUpLeg")
         and n not in ("Hips", "Scabbard", "SheathedHilt", "Body.rig", "Soldier")]

# ---------------------------------------------------------------- arms at rest (0.45 fix)
SC_PTS = gp.model_points(os.path.join(PACK, "props", "prop_02_LOD0.glb"))
SC_XF = gp.prop_xf("scutum", SC_PTS.min(0), SC_PTS.max(0))
SC_SAMPLE = SC_PTS[::max(1, len(SC_PTS) // 500)]
SKIP_L = gp.skin_skip_mask(B, "LeftHand")


def _rot_y(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def _rot_z(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def board_check(P):
    g = poses.globals_of(B, poses.locals_of(B, P))
    V = B.skin(g)
    G = g[B.names["LeftHand"]] @ SC_XF
    X = SC_SAMPLE @ G[:3, :3].T + G[:3, 3]
    N = gp.vertex_normals(V, B.tris)
    d, _pi, _vi = gp.skin_depth(V, N, X, keep=~SKIP_L)
    return float(d), float(X[:, 1].min()), G


def shield_at_side(P, tag):
    """The scutum hanging at the left side in the fist: board upright (model +Y up), its face out to
    the left and a little forward, the bottom rim clear of the floor and of the leg; the arm hanging
    with the elbow a little bent and the wrist flexed within its limits (the fist on the horizontal
    grip behind the boss). Searched over the wrist's place and the board's turn; least over the arm's
    limits, nothing in the body."""
    g = poses.globals_of(B, poses.locals_of(B, P))
    sh = g[B.names["LeftArm"]][:3, 3]
    H = g[B.names["Hips"]][:3, 3]
    # board axes in body space: width X_m back, long Y_m up, face Z_m out (+X is his left)
    base = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    best = None
    for yaw in (10, 25, 40):                      # face from out-left toward forward
        for roll in (0, 6):                       # bottom rim out from the leg
            Rm = _rot_y(yaw) @ _rot_z(roll) @ base
            Rh = Rm @ SC_XF[:3, :3].T
            for dx in (0.06, 0.10, 0.14):
                for dz in (0.0, 0.08, 0.16, 0.24):
                    for down in (0.42, 0.50, 0.56):
                        wrist = sh + np.array([dx, -down, dz])
                        P2, rep = poses.reach(B, P, "L", wrist, Rh, pole=sh + np.array([0.05, -0.3, -0.12]),
                                              limits=LIM, rolls=range(-60, 61, 20), twists=range(-90, 91, 15))
                        dep, low, _G = board_check(P2)
                        over = sum(v * v for v in rep["over_deg"].values())
                        cost = over + 4e5 * max(0.0, dep) ** 2 + 4e4 * max(0.0, 0.03 - low) ** 2 \
                            + 30.0 * dz + 1e3 * (rep["wrist_error_mm"] / 1000.0) ** 2
                        if best is None or cost < best[0]:
                            best = (cost, P2, dict(rep, board_in_body_mm=round(1000 * max(0.0, dep), 1),
                                                   board_low_m=round(low, 3), yaw_deg=yaw, roll_deg=roll,
                                                   wrist_from_shoulder=[dx, -down, dz]))
    print(tag, "shield_at_side", json.dumps(best[2]))
    return best[1], best[2]


def right_arm_hang(P, tag):
    """The right arm hanging easy: the wrist at its neutral, the hand beside the thigh, elbow a little
    bent and pointing back."""
    loc = poses.locals_of(B, P)
    loc[B.names["RightHand_d"]][1] = gp._n(LIM.J["RightHand_d"]["rest"]) if "RightHand_d" in LIM.J else loc[B.names["RightHand_d"]][1]
    P = dict(P)
    P["bones"] = poses.from_locals(B, loc)
    g = poses.globals_of(B, loc)
    sh = g[B.names["RightArm"]][:3, 3]
    best = None
    for dx in (-0.05, -0.08, -0.11):
        for dz in (0.02, 0.06):
            wrist = sh + np.array([dx, -0.53, dz])
            P2, rep = poses.reach(B, P, "R", wrist, None, pole=sh + np.array([-0.05, -0.3, -0.12]), limits=LIM)
            gg = poses.globals_of(B, poses.locals_of(B, P2))
            V = B.skin(gg)
            hand = gg[B.names["RightHand"]][:3, 3]
            N = gp.vertex_normals(V, B.tris)
            keep = ~gp.skin_skip_mask(B, "RightHand")
            d, _a, _b = gp.skin_depth(V, N, hand[None, :], keep=keep)
            over = sum(v * v for v in rep["over_deg"].values())
            cost = over + 4e5 * max(0.0, d) ** 2 + 1e3 * (rep["wrist_error_mm"] / 1000.0) ** 2
            if best is None or cost < best[0]:
                best = (cost, P2, dict(rep, hand_in_body_mm=round(1000 * max(0.0, d), 1), wrist_from_shoulder=[dx, -0.53, dz]))
    print(tag, "right_arm_hang", json.dumps(best[2]))
    return best[1], best[2]


out = {}
# ---------------------------------------------------------------- reen_guard_k
G = poses.from_clip(B, CL("guard"), 0, "reen_guard_k", role="combat_base", state="combat (2)",
                    source={"file": "hastatus_anim_pack/clips_glb/guard.glb", "frame": 0,
                            "from": "reco_guard_ref/reen_guard_k.glb frame 0 (Vladimir's reenactment guard, 18 Dec)",
                            "loop": "hastatus_anim_pack/reference/reco_guard_ref/reen_guard_k.glb",
                            "head": "0.55: reen_guard_k_head.glb, head 32 -> 3 deg against the chest (their spec 053)"},
                    props={"gladius": "RightHand", "scutum": "LeftHand", "sheathed_hilt": "hidden (scale 1e-4)"},
                    notes=["Left foot forward, weight low, the scutum's face forward and its lower rim near the "
                           "knee, the gladius low at the right hip, point forward under the shield's rim.",
                           "Thrusting over cutting: Vegetius 1.12 (punctim, non caesim); the guard keeps the point "
                           "on line and the body behind the board.",
                           "Frontage about 3 ft a man with room to work the sword (Polybius 18.30); the pose stays "
                           "inside a 0.9-1 m lane."])
out["reen_guard_k"] = G

# ---------------------------------------------------------------- relaxed
R = poses.from_clip(B, CL("march_stop_draw"), 73, "relaxed", role="relaxed_base", state="relaxed (1)",
                    source={"file": "hastatus_anim_pack/clips_glb/march_stop_draw.glb", "frame": 73,
                            "what": "after the halt (frame 83 of 157 is the halt event), before the hand goes to the hilt"},
                    props={"gladius": "sheathed (SheathedHilt shown, gladius hidden)", "scutum": "LeftHand",
                           "pila": "none in this variant"},
                    notes=["Standing easy in the line: both feet planted, gladius sheathed on the right hip "
                           "(Polybius 6.23: the sword on the right thigh), scutum hanging at the left side in the fist.",
                           "Base of relaxed_idle / relaxed_shout (0.46) and the start of draw_sword (0.47)."])
R = poses.place_hips(B, R, SPOT)
R, R["source"]["shield_arm"] = shield_at_side(R, "relaxed")
R, R["source"]["right_arm"] = right_arm_hang(R, "relaxed")
R, dy = to_floor(R)
R["source"]["floor_shift_mm"] = round(1000 * dy, 1)
out["relaxed"] = R

# ---------------------------------------------------------------- march_carry
W = poses.from_clip(B, CL("walk_march_inplace"), 9, "walk_pass")
MC = poses.copy_bones(R, W, UPPER)
MC.update({"name": "march_carry", "role": "march_base", "state": "relaxed (1), marching",
           "source": {"legs_hips": "relaxed", "upper_body": {"file": "hastatus_anim_pack/clips_glb/walk_march_inplace.glb",
                                                               "frame": 9, "what": "passing frame of the 0.42 march walk"}},
           "props": dict(R["props"]),
           "notes": ["How the kit rides on the march: trunk a little forward under the load, scutum carried in the "
                     "left fist at the side (the game's carry; on a long march it would hang on its strap), "
                     "gladius sheathed.",
                     "Base of march_walk / march_run (0.46): their loops start from its upper body."]})
# the passing frame leans the trunk to the stance side; a base pose stands square: the spine turned
# back about the forward axis by the side lean, then each arm re-solved onto its own wrist and hand
# with the elbow as a pure hinge (the walk's forearms bent a little sideways)
side = poses.measures(B, MC)["trunk_side_deg"]
locm = poses.locals_of(B, MC)
gmc = poses.globals_of(B, locm)
i_sp = B.names["Spine"]
poses._set_global_rot(B, locm, gmc, i_sp, gp.quat_mat(gp.q_axis((0.0, 0.0, 1.0), math.radians(side))) @ gmc[i_sp][:3, :3])
MC["bones"] = poses.from_locals(B, locm)
MC, MC["source"]["shield_arm"] = shield_at_side(MC, "march_carry")
MC, MC["source"]["right_arm"] = right_arm_hang(MC, "march_carry")
MC["source"]["side_lean_removed_deg"] = side
MC, dy = to_floor(MC)
out["march_carry"] = MC

# ---------------------------------------------------------------- pila_carry
gR = poses.globals_of(B, poses.locals_of(B, G))
hand_R_guard = gp._ortho(gR[B.names["RightHand"]][:3, :3])
PC = poses.copy_bones(MC, G, poses.finger_bones("R"))
gm = poses.globals_of(B, poses.locals_of(B, PC))
H = gm[B.names["Hips"]][:3, 3]
shaft = gp._n(np.array([0.0, math.cos(math.radians(10)), math.sin(math.radians(10))]))
# socket +X of the right hand is the gladius' point and, for a point-up item (props.gd POINT_UP),
# the pilum's point: turn the guard's fist so its +X is the shaft, then try rolls about the shaft
R0 = gp.quat_mat(gp._arc(hand_R_guard[:, 0], shaft)) @ hand_R_guard
best = None
for roll in range(-180, 180, 20):
    Rr = gp.quat_mat(gp.q_axis(shaft, math.radians(roll))) @ R0
    wrist = H + np.array([-0.215, 0.0, 0.20])
    wrist[1] = 1.0
    P2, rep = poses.reach(B, PC, "R", wrist, Rr, limits=LIM)
    cost = sum(v * v for v in rep["over_deg"].values())
    gl = poses.globals_of(B, poses.locals_of(B, P2))
    palm_in = gp._ortho(gl[B.names["RightHand"]][:3, :3])
    if best is None or cost < best[0]:
        best = (cost, roll, P2, rep)
cost, roll, PC, rep = best
PC.update({"name": "pila_carry", "role": "march_base_pila", "state": "relaxed (1), with pila",
           "source": {"from": "march_carry", "right_arm": "two-bone IK, wrist 21 cm right of and 20 cm ahead of the hips "
                                                          "at 1.0 m, fist from reen_guard_k, roll %d deg about the shaft "
                                                          "(least over the wrist/forearm limits)" % roll},
           "props": {"gladius": "sheathed", "scutum": "LeftHand", "pila": "2 in RightHand (socket +X = point, POINT_UP)"},
           "carry_axis": {"socket": "RightHand", "point_dir_body": [round(float(x), 4) for x in shaft],
                          "grip_from_butt": 0.42},
           "notes": ["Two pila in the right hand (Polybius 6.23: each man has two, a heavier and a lighter), "
                     "upright at the right side, point up and a little forward, butt clear of the foot.",
                     "Base of the _pila variants of relaxed_idle and the march loops (0.46) and of pila_ready (0.48)."]})
PC["source"]["ik"] = rep
out["pila_carry"] = PC

# ---------------------------------------------------------------- write + carriage
meas = {}
for n, P in out.items():
    P["measures"] = poses.measures(B, P)
    P["sole_m"] = round(sole(P), 4)
    P["over_limits_deg"] = over_limits(P)
    poses.save(P, "roman")
    meas[n] = P["measures"]
    print(n, json.dumps({"measures": P["measures"], "sole": P["sole_m"], "over": P["over_limits_deg"]}))

carr = {
    "format": "cascadeur-lite/carriage", "version": 1, "culture": "roman", "units": ["hastatus", "princeps", "triarius"],
    "bases": {"combat": "reen_guard_k", "relaxed": "relaxed", "march": "march_carry", "march_pila": "pila_carry"},
    "stance": {"combat_width_m": meas["reen_guard_k"]["stance_width_m"], "combat_depth_m": meas["reen_guard_k"]["stance_depth_m"],
               "lead_foot": "L", "relaxed_width_m": meas["relaxed"]["stance_width_m"],
               "lane_m": [0.9, 1.0]},
    "lean_deg": {"combat": meas["reen_guard_k"]["trunk_lean_deg"], "relaxed": meas["relaxed"]["trunk_lean_deg"],
                 "march": meas["march_carry"]["trunk_lean_deg"]},
    "shield": {"item": "scutum", "mount": "fist", "socket": "LeftHand",
               "note": "the scutum is held by a horizontal grip behind the boss in the left fist (Polybius 6.23 "
                       "gives about 2.5 x 4 ft); the arm is not strapped, so the fist sets the board"},
    "weapon": {"item": "gladius", "socket": "RightHand", "sheath": "right hip (Scabbard / SheathedHilt bones)",
               "missile": {"item": "pilum", "count": 2, "socket": "RightHand", "since": "0.48"}},
    "mounts": {"fist": "props.gd seat on the hand socket (scutum, Roman)",
               "forearm": "porpax on the forearm + antilabe in the fist (cascadeur_lite.mount.forearm_entry): "
                          "Punic/Libyan aspis, Greek hoplon (0.52)"},
}
with open(os.path.join(poses.DIR, "roman", "carriage.json"), "w", encoding="utf-8") as fh:
    json.dump(carr, fh, indent=1)
print("carriage:", json.dumps(carr["stance"]), json.dumps(carr["lean_deg"]))
