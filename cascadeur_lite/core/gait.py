"""0.17: a relaxed walk cycle and a breathing stance, both seamless loops (no Blender needed).

make_walk(): one gait cycle (two steps) with what makes a walk read as a person and not a
pair of sliding feet:
  - the foot rolls: heel strike with the toes up, flat foot, heel rise and push off the
    ball, the toes lifted again before the next strike;
  - the swing foot travels on a minimum-jerk path, highest early in the swing;
  - the pelvis is highest over the standing foot (mid-stance), lowest in double support,
    sways toward the standing foot, turns with the swinging leg and drops on the swing
    side; the chest turns against it;
  - the arms swing against the legs, more forward than back, the elbow bends as the hand
    comes forward;
  - the head stays level and looks a few metres ahead.
The hips are lowered on any frame where a standing leg would have to over-stretch, so the
knees never lock or pop.

in_place=True (the default) gives the game clip: the body stays over the origin and the
feet slide back at exactly the walk speed (doc["walk"]["speed_mps"]); move the character
at that speed and the feet stay put on the ground. in_place=False walks forward (-Y).
The last key equals the first (in place), so the clip loops without a pop.

make_breath(): a standing stance that breathes. style "ease" (at ease: weight on one leg,
slow deep breaths, arms hanging) or "guard" (combat stance from the pose library: faster
breathing, knees soft). All periods divide the clip length, so it loops.

Root space: origin on the ground, facing -Y, Z up, metres, leg length 0.9 (scale_doc for
another rig). Rotations "q" are written with "q_space": "rest".
"""
import math

import numpy as np

from . import animjson as aj
from .strikes import _rz, _rx, _quat, SHOULDER_OFFSET, ARM_LENGTH
from . import load as _load
from . import live as _live

SOLE = 0.04             # point height of a flat foot (library convention)
ANKLE = 0.045           # ankle above the foot point
HEEL = np.array([0.0, 0.07, -SOLE])     # heel contact, foot-local (toes at -Y)
BALL = np.array([0.0, -0.12, -SOLE])    # ball of the foot, foot-local
REACH = 0.965
# 0.26: walking, the standing knee nearly straightens at mid-stance (5 to 8 degrees, Perry):
# hip joint to ankle up to 0.991 of the leg (REACH keeps the 30-degree soft knee of the
# stances and the run), the pelvis target set above it so that limit decides mid-stance
WALK_REACH = 0.991
H_MID, H_LOW = 1.0, 0.94       # were 0.935 / 0.89 (with REACH: a knee never under 30 deg)
# neutral upper body (MetaHuman-like rest): the chest point a little ahead of the hips, the
# head point about 6 cm ahead of the chest (the neck's own forward curve). Placing the head
# further back makes the neck bend back and the chest look pushed out.
CHEST_OFF = np.array([0.0, -0.012, 0.33])
HEAD_OFF = np.array([0.0, -0.062, 0.255])
EASE_CROUCH = 0.012     # 0.28: at ease the knees stay soft (hips raised 4.4 cm by hip_drop 0)
# the head point turns forward with the chest: the neck is short, so a head point 1.5 cm
# too far back bends it back 25 deg (the "chest out, hollow back" look)
NECK_PITCH_WALK, NECK_PITCH_STAND = 3.0, 1.8
# 0.27 walking: the arm's swing at the hand (centre and gain over arm_swing), the head's nod
# (degrees at the low point of the bob) and its roll over the standing leg
ARM_SWING_MID, ARM_SWING_GAIN = 0.0, 1.4
HEAD_NOD_DEG, HEAD_ROLL_DEG = 2.5, 2.0
# 0.37: walking, the standing knee always straightens to this share of the leg at mid-stance
# (no "half crouch" under a load: the load leans the chest and punches the weight acceptance
# instead) and a held shield bends the trunk sideways at most SIDE_BEND_MAX degrees
WALK_REACH_RANGE = (0.988, 0.992)
SIDE_BEND_MAX = 1.2
SHIELD_CARRY = ("auto", "side", "front", "overhead")
# 0.37: the character of a walk (style=). Every knob is a scale (1 = neutral) or an addition
# (0 = neutral); "neutral" is the walk of 0.36 exactly. soldier_march is the hastatus march
# (the "bold" code path: quick knee drive, heel plant punch, wider base, shoulder girdle
# forward, a nod 2 frames after the heel strike).
STYLES = {
    "neutral": {},
    "soldier_march": {"bold": True},
    # triarii / hoplites: little bob, the whole foot set down, a short right arm swing, a
    # strong chest counter-turn
    "heavy_veteran": {"bob": 0.55, "strike_k": 0.6, "push_add": -6.0, "lift": 0.045,
                      "arm_R": 0.55, "chest_yaw": 1.6, "sway": 0.85, "lean_add": 2.0,
                      "stance_add": 0.02, "step": 0.97},
    # velites / slingers / archers: springy, trunk leant 9-11 deg, a high foot swing, the head
    # looking around
    "skirmisher": {"bob": 1.2, "lean_to": 10.0, "lift": 0.075, "lift_at": 0.25, "arm": 1.15,
                   "step": 1.04, "speed": 1.06, "look_deg": 8.0, "push_add": 4.0},
    # a tired unit / a retreat: head and chest down, the foot barely clears, more sway
    "exhausted": {"head_down": 14.0, "lean_add": 5.0, "lift": 0.036, "sway": 1.6, "arm": 0.6,
                  "step": 0.9, "speed": 0.86, "strike_k": 0.75},
}
ARM_BEND_MIN = 12.0
ARM_BEND_BACK = 0.92
# 0.27: the chest turns against the pelvis with the arms (was 4.5: the trunk read as stiff)
CHEST_YAW_DEG = 7.5


def _ry(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _mj(s):
    """Minimum-jerk 0..1."""
    s = min(1.0, max(0.0, s))
    return s * s * s * (10 - 15 * s + 6 * s * s)


def _smooth(s):
    s = min(1.0, max(0.0, s))
    return s * s * (3 - 2 * s)


def _interp(table, s):
    """Piecewise smoothstep through [(s, value), ...] (s ascending)."""
    if s <= table[0][0]:
        return table[0][1]
    for (s0, v0), (s1, v1) in zip(table, table[1:]):
        if s <= s1:
            return v0 + (v1 - v0) * _smooth((s - s0) / (s1 - s0))
    return table[-1][1]


def _r3(v):
    return [round(float(x), 5) for x in v]


def _drive_swing(s):
    """Masculine active stride progression (0..1): faster knee drive off push-off than symmetric
    minimum-jerk, reaches full forward extension around s~0.88 and plants decisively into heel
    strike instead of hovering/braking gently in mid-air."""
    s = min(1.0, max(0.0, s))
    mj = _mj(s)
    # Blend early forward knee drive + slight reach-and-retract ("pawing" authority) before strike
    early = 1.0 - (1.0 - s) ** 2.15
    paw = 0.032 * math.sin(math.pi * (s ** 1.7))
    return min(1.012, 0.62 * mj + 0.38 * early + paw)


def _foot_state(u, side_x, toe_out, stride, y_strike, stance=0.62, strike_pitch=16.0,
                push_pitch=36.0, lift=0.055, nxt=None, flat_at=0.09, rise_at=0.40,
                lift_at=0.27, lift_w=0.19, gz=None, slope=0.0, bold=False):
    """Foot point and rotation of one foot at gait phase u (0 = its heel strike), in the
    travelling frame. nxt = (side_x, toe_out, y_strike) of the next step when steps differ
    (variation). 0.23: gz = (ground height under this step, under the next step, "up" |
    "down" | None for stairs), slope = ground pitch in degrees (+ uphill along -Y): the
    foot rolls on that ground. Returns (point, R, on_ground)."""
    Ryaw = _rz(toe_out)
    z0, z1, mode = gz if gz is not None else (0.0, 0.0, None)
    Rs = _rx(-slope) if slope else None
    # flat_at: heel rocker ends; rise_at: the heel starts to come up
    if u < stance:
        base = np.array([side_x, y_strike, SOLE])
        if u < flat_at:            # heel rocker: toes come down around the heel
            pitch = -strike_pitch * (1 - _smooth(u / flat_at))
            # (a negative strike pitch lands on the ball: stairs going down)
            piv = base + Ryaw @ (BALL if pitch > 0 else HEEL)
        elif u < rise_at:
            pitch, piv = 0.0, None
        else:                      # heel rise: the foot turns over the ball
            pitch = push_pitch * ((u - rise_at) / (stance - rise_at)) ** 1.6
            piv = base + Ryaw @ BALL
        R = Ryaw @ _rx(pitch)
        p = base if piv is None else piv + R @ (-(BALL if pitch > 0 else HEEL))
        if Rs is not None:         # the whole foot pitched with the ground under it
            p, R = base + Rs @ (p - base), Rs @ R
        return p + np.array([0.0, 0.0, z0]), R, True
    # swing: from the toe-off state to the next heel strike, a stride ahead
    s = (u - stance) / (1 - stance)
    kw = dict(flat_at=flat_at, rise_at=rise_at, slope=slope, bold=bold)
    p0, R0, _ = _foot_state(stance - 1e-6, side_x, toe_out, stride, y_strike, stance,
                            strike_pitch, push_pitch, lift, gz=(z0, z0, mode), **kw)
    nx, nt, ny = nxt if nxt is not None else (side_x, toe_out, y_strike - stride)
    p1, R1, _ = _foot_state(0.0, nx, nt, stride, ny, stance, strike_pitch, push_pitch, lift,
                            gz=(z1, z1, mode), **kw)
    if bold:
        # Confident stride: foot clears low and purposeful, snaps toes up late and drives DOWN into the ground
        pitch = _interp([(0.0, push_pitch), (0.26, 6.0), (0.68, -4.0), (0.90, -strike_pitch * 1.05), (1.0, -strike_pitch)], s)
        k = _drive_swing(s)
        p = p0 + (p1 - p0) * k
        # Peak lift shifted slightly forward (s~0.36) so knee drives forward TOGETHER with lift (no crane-step),
        # plus steeper downward velocity at s->1.0 for an authoritative heel plant
        arc = 0.72 * math.exp(-((s - 0.36) / 0.22) ** 2) + 0.38 * (math.sin(math.pi * s) ** 0.82) * (1.0 - 0.25 * s)
        p[2] += lift * arc
    else:
        pitch = _interp([(0.0, push_pitch), (0.3, 4.0), (0.7, -6.0), (1.0, -strike_pitch)], s)
        k = _mj(s)
        p = p0 + (p1 - p0) * k
        if mode == "up":               # stairs up: the foot rises early, clears the nosing, then reaches
            p[2] = p0[2] + (p1[2] - p0[2]) * _smooth(s / 0.55)
        elif mode == "down":           # stairs down: forward over the edge first, then lowers
            p[2] = p0[2] + (p1[2] - p0[2]) * _smooth((s - 0.4) / 0.6)
        p[2] += lift * (math.exp(-((s - lift_at) / lift_w) ** 2) + 0.25 * math.sin(math.pi * s))
    R = _rz(toe_out + (nt - toe_out) * _mj(s)) @ _rx(pitch)
    return p, (Rs @ R if Rs is not None else R), False



def _rig_foot(foot, slope_deg=0.0):
    """foot = (ball_fwd, ankle_h, toe_h) of the target rig, in template units (rig / k0):
    how far the toe joint is ahead of the ankle, and how high the ankle and the toe joint
    stand over a flat floor. Returns a function (p, R) -> the rig's ankle for a template foot
    point p with orientation R, so the rig's toe joint stays over the template ball while the
    heel rises (it pivots about the toe joint, not about a point on the floor). None: no rig."""
    if not foot:
        return None
    bf, ah, th = (float(x) for x in foot)
    c = np.array([0.0, BALL[1] + bf, BALL[2] + ah - th])
    Rs = _rx(-slope_deg) if slope_deg else np.eye(3)
    up = Rs @ np.array([0.0, 0.0, th])
    ch = c + np.array([0.0, 0.0, th])           # the same point at a flat foot

    def ankle(p, R):
        # 0.25: toes up (heel strike, the end of the swing) the foot turns as one piece about
        # the heel; the toe joint lifts instead of the heel sinking into the floor (the floor
        # fix then flattened a 16 degree strike to 10). Both ways meet at a flat foot.
        # Not downhill (the foot heading down the slope): there the higher ankle at the strike
        # over-reaches the leg (the rig's toe joint then dipped 1 cm and slid 2 cm).
        fw = R @ np.array([0.0, -1.0, 0.0])
        if fw[1] * slope_deg <= 0.5 and (Rs.T @ fw)[2] > 0.0:
            return p + R @ ch
        return p + R @ c + up
    return ankle


def make_walk(cycle_s=1.1, step_m=0.62, fps=30, in_place=True, arm_length=None,
              shoulder_offset=None, arm_swing=17.0, name="walk_free", load=None, body_kg=70.0,
              terrain="road", cycles=1, variation=0.0, seed=0, speed=None, gait=None,
              slope=0.0, stairs=None, stair_rise=0.17, stair_tread=0.29, foot=None, live=None,
              shield_carry="auto", style=None, midstance_reach=None, shield_side_x=0.225,
              weapon_carry=None, arms=None, foot_strike=None):
    """One relaxed gait cycle (left heel strike to the next one), keyed every frame,
    frame N+1 = frame 1. See the module docstring. load: a kit (core.load.KITS name or item
    list); its weight changes posture and timing as core.load.effects() describes.
    cycles=K, variation>0 (1 = natural, see _variation): K different gait cycles in one clip,
    no two steps alike, the whole clip still loops.
    speed (m/s) or gait ("walk", "brisk", "jog", see GAITS): sets the speed by the Froude
    number Fr = v^2 / (g * leg); step length, timing, bob, arm swing and lean follow it by
    dynamic similarity (see _speed_params). Above Fr 0.5 (about 2.2 m/s) it runs: flight phase,
    spring-mass pelvis (lowest at mid-stance), bent arms, heel kick. The default stays the
    relaxed walk of 0.17.
    0.23: slope (degrees, + uphill) or stairs ("up" | "down", stair_rise / stair_tread in
    metres): see _ground. The ground rises along -Y; in place, the body stays on the
    origin and doc["walk"]["ground"]["grade"] says how much height the root gains per metre
    (move the character along the slope or the stairs at the walk speed).
    foot=(ball_fwd, ankle_h, toe_h): 0.24, the target rig's foot (see _rig_foot); the foot
    points become the rig's ankles, so its toe joint does not slide at push-off.
    0.37: style = "neutral" | "soldier_march" | "heavy_veteran" | "skirmisher" | "exhausted"
    (see STYLES); None = soldier_march for a shield carried at the side, else neutral (as
    0.36). midstance_reach (0.988-0.992 of the leg, WALK_REACH by default): how straight the
    standing knee gets at mid-stance on a walk, whatever the load. shield_carry = "auto"
    (front, as 0.36) | "side" (along the left thigh, the board parallel to the march,
    shield_side_x metres out from the shoulder) | "front" (35-45 deg in front of the body) |
    "overhead" (testudo: the left hand holds it over the head, shorter steps).
    0.38: gait="combat_run" (3.4-3.8 m/s, speed= picks one) or "charge" (4.4-5.0 m/s): see
    RUN_STYLE. On those runs the shield (shield_carry side | front) is pressed to the body and
    weapon_carry = "gladius_low" | "pilum_ready" | "spear_mid" | "unarmed" keeps the right hand
    in its lane (RUN_WEAPON); in the charge arms = "shield_ram" (shield forward as a wedge, the
    sword at the hip) | "weapon_raised" (sword or pilum up over the shoulder).
    0.44: foot_strike = "heel" | "mid" | "fore" (None = "heel"): how the foot meets the
    ground. Heel: the toes come up late in the swing, the heel touches first, the foot lowers
    over a few frames, rolls onto the ball and pushes off the toes (walks always did this; runs
    now do it too, see FOOT_STRIKE). "mid" is the 0.43 run (lands nearly flat)."""
    if weapon_carry not in (None, "unarmed") and weapon_carry not in RUN_WEAPON:
        raise ValueError(f"weapon_carry {weapon_carry!r}: gladius_low | pilum_ready | spear_mid | unarmed")
    if arms not in (None, "shield_ram", "weapon_raised"):
        raise ValueError(f"arms {arms!r}: shield_ram | weapon_raised")
    if shield_carry not in SHIELD_CARRY:
        raise ValueError(f"shield_carry {shield_carry!r}: one of {SHIELD_CARRY}")
    if style is not None and style not in STYLES and style != "auto":
        raise ValueError(f"style {style!r}: one of {sorted(STYLES)}")
    al = float(arm_length or ARM_LENGTH)
    sp = _speed_params(speed, gait, step_m, cycle_s)
    if foot_strike not in (None, "heel", "mid", "fore"):
        raise ValueError(f"foot_strike {foot_strike!r}: heel | mid | fore")
    if sp["run"]:                       # 0.44: the run lands on the heel unless told otherwise
        sp = dict(sp, **FOOT_STRIKE[foot_strike or "heel"])
    elif foot_strike == "fore":
        sp = dict(sp, **FOOT_STRIKE["fore"])
    step_m, cycle_s = sp["step_m"], sp["cycle_s"]
    run = sp["run"]
    gnd = _ground(slope, stairs, stair_rise, stair_tread)
    rf = _rig_foot(foot, gnd["slope_deg"] if gnd else 0.0)
    if gnd and run:
        raise ValueError("slopes and stairs are for walking gaits (walk, brisk), not running")
    if gnd:
        sp = _ground_sp(sp, gnd)
        step_m, cycle_s = sp["step_m"], sp["cycle_s"]
    so = {s: np.asarray((shoulder_offset or SHOULDER_OFFSET)[s], float) for s in "LR"}
    e = _load.effects(load, body_kg)
    carry = "front" if shield_carry == "auto" else shield_carry
    if run:                                  # 0.38: the styles are walking styles
        style = "neutral"
    elif style in (None, "auto"):
        style = "soldier_march" if (carry == "side" and e["shield_L"]) else "neutral"
    ST = STYLES[style]
    walking = not run and not gnd
    if walking:
        # 0.37: the load does not lower the hips on a walk (that bent the standing knee into a
        # crouch at mid-stance); it leans the chest and the weight acceptance dips instead
        e = dict(e)
        e["pelvis_drop_m"] = 0.0
        e["trunk_lean_deg"] = e["trunk_lean_deg"] + 0.5 * e["load_frac"] * 10.0
        e["side_bend_deg"] = max(-SIDE_BEND_MAX, min(SIDE_BEND_MAX, e["side_bend_deg"]))
        r_ = float(midstance_reach) if midstance_reach is not None else WALK_REACH
        if not WALK_REACH_RANGE[0] <= r_ <= WALK_REACH_RANGE[1]:
            raise ValueError(f"midstance_reach {r_}: {WALK_REACH_RANGE[0]}..{WALK_REACH_RANGE[1]}")
        sp = dict(sp, reach=r_)
    bold_march = bool(ST.get("bold"))
    if bold_march:
        # Confident, masculine, slightly aggressive soldier march:
        # chest-led forward intent, grounded base, crisp heel slap, full straight-leg power drive
        e = dict(e)
        e["side_bend_deg"] = min(e["side_bend_deg"], 1.0)
        e["pelvis_drop_m"] = 0.0 if walking else 0.003
        e["strike_knee_m"] = 0.012          # sharper weight-acceptance punch right after heel strike
        e["trunk_lean_deg"] = max(e["trunk_lean_deg"], 5.8)
        e["head_forward_deg"] = 1.5         # chin slightly tucked, eyes locked forward (not craning neck)
        e["arm_swing_scale"] = max(e["arm_swing_scale"], 0.95)
        e["stance_frac"] = 0.61             # punchier, less plodding ground time
        e["step_scale"] = 0.98
        e["speed_scale"] = 1.0
    if not bold_march and ST:
        e = dict(e)
        e["step_scale"] *= ST.get("step", 1.0)
        e["speed_scale"] *= ST.get("speed", 1.0)
        e["arm_swing_scale"] *= ST.get("arm", 1.0)
        e["sway_scale"] *= ST.get("sway", 1.0)
        e["stance_frac"] += ST.get("stance_add", 0.0)
        e["head_forward_deg"] += ST.get("head_down", 0.0)
        e["trunk_lean_deg"] += ST.get("lean_add", 0.0)
        if "lean_to" in ST:
            e["trunk_lean_deg"] = max(e["trunk_lean_deg"], ST["lean_to"] - sp["lean"])
    if sp["name"] in RUN_STYLE:
        # 0.38: an armed run goes at the ordered speed: the kit leans the trunk, it does not
        # shorten the stride (a unit's run speed is a game number)
        e = dict(e)
        e["step_scale"], e["speed_scale"] = 1.0, 1.0
        # the run's own lean already carries the kit (12-15 deg running, 18-22 charging):
        # the load adds a quarter of its walking lean, the total stays in the band
        e["trunk_lean_deg"] *= 0.25
    if carry == "overhead" and e["shield_L"]:
        e = dict(e)
        e["step_scale"] *= 0.8                  # testudo: short, close steps
        e["arm_swing_scale"] *= 0.5
    v0 = 2.0 * step_m / cycle_s
    step_m = step_m * e["step_scale"]
    cycle_s = 2.0 * step_m / (v0 * e["speed_scale"])
    stance_f = e["stance_frac"] + sp["stance_add"]
    lean, side, hfwd = e["trunk_lean_deg"] + sp["lean"], e["side_bend_deg"], e["head_forward_deg"]
    if sp["name"] in RUN_STYLE:
        lean = min(max(lean, RUN_STYLE[sp["name"]]["lean_band"][0]), RUN_STYLE[sp["name"]]["lean_band"][1])
    LV = _live.parse(live)                   # 0.28: liveliness sliders (core/live.py)
    # above 1 the swing grows half as fast (the gain on the swing makes a doubled one a windmill)
    ka = LV["arms"] if LV["arms"] <= 1.0 else 1.0 + 0.5 * (LV["arms"] - 1.0)
    arm_swing = arm_swing * e["arm_swing_scale"] * sp["arm_scale"] * ka
    # the pelvis list lifts the standing hip: above 1 it grows slowly (the leg would lock)
    kr = min(LV["pelvis"], 1.0) + 0.3 * max(LV["pelvis"] - 1.0, 0.0)
    fk = dict(stance=stance_f,
              strike_pitch=(20.0 if bold_march else sp["strike_pitch"] * e["strike_pitch_scale"]
                            * ST.get("strike_k", 1.0)),
              push_pitch=sp["push_pitch"] + e["push_pitch_add"] + (3.0 if bold_march else ST.get("push_add", 0.0)),
              lift=(0.046 if bold_march else ST.get("lift", sp["lift"])),
              flat_at=(0.065 if bold_march else sp["flat_frac"] * (0.62 + sp["stance_add"])),
              rise_at=(0.39 if bold_march else sp["rise_frac"] * (0.62 + sp["stance_add"])),
              lift_at=ST.get("lift_at", sp["lift_at"]), lift_w=sp["lift_w"], bold=bold_march)
    n = int(round(cycle_s * fps))
    T = n / float(fps)
    stride = 2.0 * step_m
    if sp["name"] in RUN_STYLE:
        # 0.38: the ordered speed exactly (a whole number of frames per cycle would round a
        # 4.4 m/s charge to 4.3): the stride takes up the rounding
        stride = 2.0 * step_m / cycle_s * T
        step_m = stride / 2.0
    v = stride / T
    feet_x = {"L": 0.105, "R": -0.105} if bold_march else {"L": 0.085, "R": -0.085}
    toe_out = {"L": 10.0, "R": -10.0} if bold_march else {"L": 6.0, "R": -6.0}
    # flat-foot point ahead of the hips at the strike: a share of the ground the body
    # covers while the foot is down (0.34 m for the relaxed walk)
    # (the load lengthens the stance at the push-off end: it does not move the strike)
    strike_ahead = sp["ahead"] * 2.0 * sp["step_m"] * (0.62 + sp["stance_add"])
    K = max(1, int(cycles))
    N = n * K
    var = _variation(K, variation, seed)
    leg = 0.9
    h_mid, h_low = sp["h_mid"], sp["h_low"]  # pelvis height: mid-stance / double support
    h_mid -= e["pelvis_drop_m"]              # (running: lowest at mid-stance, see state)
    h_low -= e["pelvis_drop_m"] + e["strike_knee_m"]
    if "bob" in ST:                          # 0.37: the style's bob grows down from the top
        h_low = h_mid - (h_mid - h_low) * ST["bob"]

    grade = gnd["grade"] if gnd else 0.0     # root height gained per metre travelled

    def zline(y):                            # the root's height on the ground line
        return -grade * y

    def zfoot(y):                            # the ground under a step's flat-foot point
        if gnd and gnd["mode"]:              # stairs: the tread this step lands on
            return gnd["rise_signed"] * round((-y - strike_ahead) / gnd["tread"])
        return zline(y)

    ground_under = {}                        # (frame, side): the lower ground of the step in hand

    def state(f):
        g = var["warp"]((f - 1) / float(n))   # gait phase in cycles, 0..K (time-warped)
        u = g % 1.0
        hip_y = -v * g * T
        hips = np.array([0.0, hip_y, 0.0])
        # sway toward the standing foot, highest over it (mid-stance at u .31 / .81)
        if bold_march:
            # Grounded warrior weight shift: dwells slightly over the pillar leg without drunken wobble
            sw_ph = 2 * math.pi * (u - 0.06)
            sw_wave = math.sin(sw_ph) + 0.14 * math.sin(3 * sw_ph)
            hips[0] = (0.023 * e["sway_scale"] * LV["pelvis"] * var["sway"](g) * sw_wave
                       + 0.002 * side + var["shift"](g))
        else:
            hips[0] = (0.021 * e["sway_scale"] * LV["pelvis"] * var["sway"](g) * math.sin(2 * math.pi * (u - 0.06))
                       + 0.002 * side + var["shift"](g))
        hips[1] += (0.011 if bold_march else 0.006) * math.sin(4 * math.pi * (u - 0.06))   # forward surge off push-off
        if run:     # spring-mass: the pelvis sinks into the stance, rises in the flight
            c = 0.5 * (h_mid + h_low)
            hips[2] = c - 0.5 * (h_mid - h_low) * LV["pelvis"] * var["bob"](g) * math.cos(4 * math.pi * (u - 0.5 * stance_f))
        elif bold_march:
            # Asymmetric weight-plant & power-drive curve: sharp authoritative drop right onto the heel strike
            # (u ~ 0.07 / 0.57), followed by strong straight-leg drive and proud carry through mid-stance
            ph2 = 4 * math.pi * (u - 0.32)
            wave = 0.5 * (1.0 + math.cos(ph2) + 0.24 * math.sin(ph2))
            hips[2] = h_low + (h_mid - h_low) * var["bob"](g) * min(1.0, max(0.0, wave))
        else:       # inverted pendulum: highest over the standing foot
            hips[2] = h_low + (h_mid - h_low) * var["bob"](g) * 0.5 * (1 + math.cos(4 * math.pi * (u - 0.31)))
            if LV["pelvis"] != 1.0:          # 0.28: more bob grows down from its top (the
                # straight standing leg stays as it is); less settles toward the middle
                top = h_low + (h_mid - h_low) * var["bob"](g)
                piv = top if LV["pelvis"] > 1.0 else top - 0.5 * (h_mid - h_low) * var["bob"](g)
                hips[2] = piv - (piv - hips[2]) * LV["pelvis"]
        hips[2] += zline(-v * g * T)
        feet = {}
        for s, off in (("L", 0.0), ("R", 0.5)):
            uu = (g - off) % 1.0
            # the stride this foot is in started at its last heel strike
            gs = g - uu
            j = int(math.floor(gs + 1e-9))
            st = var["step"][s]
            a, b = st[j % K], st[(j + 1) % K]
            y_strike = -v * gs * T - strike_ahead + a[2]
            nxt = (feet_x[s] + b[0], toe_out[s] + b[1], -v * (gs + 1) * T - strike_ahead + b[2])
            gz = None
            if gnd:
                gz = (zfoot(y_strike), zfoot(nxt[2]), gnd["mode"])
                ground_under[(f, s)] = min(gz[0], gz[1])
            feet[s] = _foot_state(uu, feet_x[s] + a[0], toe_out[s] + a[1], stride, y_strike,
                                  nxt=nxt, gz=gz, slope=gnd["slope_deg"] if gnd else 0.0, **fk)
        return u, hips, feet, g

    # pelvis height: never over-stretch a standing leg (soft knee kept)
    raw = [state(f) for f in range(1, N + 1)]
    hz = []
    for f_, (u, hips, feet, g) in enumerate(raw, 1):
        z = hips[2]
        for s, (p, R, on) in feet.items():
            # 0.26: with the pelvis list (the standing side's hip joint sits higher)
            hip = hips + (_rz(-5.0 * LV["pelvis"] * math.cos(2 * math.pi * u))
                          @ _ry(-5.0 * kr * math.sin(2 * math.pi * (u - 0.06)))
                          @ np.array([0.1 if s == "L" else -0.1, 0, 0]))
            ankle = rf(p, R) if rf else p + R @ np.array([0, 0, ANKLE])
            d = ankle - hip
            horiz = math.hypot(d[0], d[1])
            L = leg * sp.get("reach", REACH)
            # 0.28: on stairs also the foot just off the lower tread behind the body (it
            # overreached at the push-off once the pelvis sat at the hip joints)
            if (on or p[2] < ground_under.get((f_, s), 0.0) + SOLE + 0.03
                    or (gnd and gnd["mode"] and d[1] > 0.0)):
                z = min(z, ankle[2] + math.sqrt(max(L * L - horiz * horiz, 0.0)))
        hz.append(z)
    # smooth the clamp around the loop (above the ground line, which loops)
    zl = np.array([zline(-v * r[3] * T) for r in raw])
    hz = np.array(hz) - zl
    for _ in range(3):
        hz = np.minimum(hz, 0.25 * np.roll(hz, 1) + 0.5 * hz + 0.25 * np.roll(hz, -1))
        hz = 0.25 * np.roll(hz, 1) + 0.5 * hz + 0.25 * np.roll(hz, -1)
    hz = hz + zl
    drop_max = float(max(r[1][2] - z for r, z in zip(raw, hz)))

    keys = []
    on_frames = {"L": [], "R": []}
    hz_mid = 0.5 * (float(np.max(hz)) + float(np.min(hz)))
    hz_amp = 0.5 * (float(np.max(hz)) - float(np.min(hz)))
    nod_lag = max(1, int(round(0.05 * N)))
    for i, f in enumerate(list(range(1, N + 1)) + [N + 1]):
        u, hips, feet, g = raw[i] if f <= N else raw[0]
        for s in "LR":
            if feet[s][2]:
                on_frames[s].append(f)
        hips = hips.copy()
        hips[2] = hz[i % N]
        if f > N and not in_place:          # the travelling clip goes on K strides
            shift = np.array([0, stride * K, -grade * stride * K])
            hips = hips - shift
            feet = {s: (p - shift, R, on) for s, (p, R, on) in feet.items()}
        ya = var["yaw"](g)
        yaw_h = -(5.6 if bold_march else 5.0) * sp["turn"] * LV["pelvis"] * ya * math.cos(2 * math.pi * u)
        roll_h = -(5.4 if bold_march else 5.0) * kr * math.sin(2 * math.pi * (u - 0.06))
        yaw_c = CHEST_YAW_DEG * ST.get("chest_yaw", 1.0) * sp["turn"] * LV["trunk"] * ya * math.cos(2 * math.pi * u)
        roll_c = (1.8 * LV["trunk"] * math.sin(2 * math.pi * (u - 0.09))) if bold_march else 0.0
        # Trunk inertia: subtle 2-frame lagged forward pitch compression on heel strike from carried armour
        trunk_imp = 1.15 * ((hz_mid - hz[(i - max(1, nod_lag)) % N]) / max(hz_amp, 1e-4)) if bold_march else 0.0
        lv = lean + var["lean"](g) + trunk_imp
        Rh = _rz(yaw_h) @ _ry(roll_h) @ _rx(0.55 * lv)          # the lean starts at the hips
        Rt = _ry(-side + 0.3 * roll_c) @ _rx(lv)                # trunk lean from the load
        Rc = _rz(yaw_c) @ _ry(-side + roll_c) @ _rx(1.0 + lv)
        breath = math.sin(2 * math.pi * 2 * u)
        ch = hips + np.array([-0.35 * hips[0], 0.0, 0.0]) + Rt @ (CHEST_OFF + np.array([0.0, 0.0, 0.003 * breath]))
        if bold_march:
            # Independent shoulder-girdle dynamics: 2-frame vertical weight settle + opposite-leg clavicle protraction
            sh_settle = -0.0065 * ((hz_mid - hz[(i - max(1, nod_lag)) % N]) / max(hz_amp, 1e-4))
            c_r = math.cos(2 * math.pi * (u - 0.05))   # +1 when left heel strikes / right shoulder drives forward
            sh = {
                "L": ch + Rc @ (so["L"] + np.array([0.0, 0.007 * c_r, sh_settle - 0.002])),
                "R": ch + Rc @ (so["R"] + np.array([0.0, -0.011 * c_r, sh_settle + 0.003 * c_r])),
            }
        else:
            sh = {s: ch + Rc @ so[s] for s in "LR"}
        p = {"hips": hips, "chest": ch, "shoulder_L": sh["L"], "shoulder_R": sh["R"]}
        # head: steady, a little ahead of the chest (further forward under a load)
        gl = var["glance"](g)                           # a slow look around, degrees
        if ST.get("look_deg"):                          # 0.37 skirmisher: scans to the sides
            gl += ST["look_deg"] * math.sin(2 * math.pi * (g / K + 0.15))
        # 3-frame (~100ms) cranio-cervical lag on head nod & roll for physical helmet inertia
        hlag = max(2, int(round(0.09 * n))) if bold_march else nod_lag
        nod = HEAD_NOD_DEG * LV["head"] * (hz_mid - hz[(i - hlag) % N]) / max(hz_amp, 1e-4)
        roll_hd = HEAD_ROLL_DEG * LV["head"] * math.sin(2 * math.pi * (u - (0.18 if bold_march else 0.14)))
        yaw_hd = (0.12 * CHEST_YAW_DEG * LV["head"] * math.cos(2 * math.pi * (u - 0.10))) if bold_march else (yaw_c * 0.15)
        p["head"] = ch + _rz(yaw_hd + 0.3 * gl) @ _ry(-0.5 * side + roll_hd) @ _rx(NECK_PITCH_WALK + 0.81 * lv + 0.3 * hfwd + nod) @ HEAD_OFF
        q = {"hips": _quat(Rh), "chest": _quat(Rc)}
        for s, (fp, R, on) in feet.items():
            p["foot_" + s] = rf(fp, R) if rf else fp
            q["foot_" + s] = _quat(R)
        # arms: against the legs (left arm forward when the right heel strikes, u .5)
        pole = {}
        for s, ph in (("L", 0.5), ("R", 0.0)):
            c = math.cos(2 * math.pi * (u - ph - 0.04))    # a beat behind the leg
            lat = 0.045 if s == "L" else -0.045
            run_kit = run and (arms or weapon_carry or e["shield_L"])
            if run_kit and ((s == "L" and e["shield_L"]) or (s == "R" and (arms or weapon_carry) not in (None, "unarmed"))):
                # 0.38: kit on an armed run rides with the chest (a small bounce only)
                if s == "L":
                    off = RUN_SHIELD["shield_ram" if arms == "shield_ram" else
                                     ("front" if carry in ("front", "overhead") or arms else "side")]
                    pv = np.array([0.30, 0.10, -0.10])
                else:
                    key_ = arms if arms else weapon_carry
                    off, pv = RUN_WEAPON[key_], RUN_POLE[key_]
                bounce = np.array([0.0, 0.006 * c, 0.008 * math.sin(4 * math.pi * u)])
                hand = ch + Rc @ (off + bounce)
                p["hand_" + s] = hand
                pole["arm_" + s] = (sh[s] + hand) / 2 + Rc @ pv
            elif s == "L" and e["shield_L"]:
                if carry == "overhead":
                    # 0.37 testudo: the upper arm up and forward, the elbow bent, the fist above
                    # the head a little to the left; the board rides on it, face up
                    hand = sh[s] + Rc @ _rx(-1.0 * c) @ np.array([-0.02, -0.16, 0.40])
                    p["hand_" + s] = hand
                    pole["arm_" + s] = (sh[s] + hand) / 2 + Rc @ np.array([0.30, 0.05, -0.05])
                elif carry == "side":
                    # Masculine march carry: left arm held comfortably wider to the left so the curved
                    # scutum clears the striding left leg, greave, and tunic completely
                    hand = sh[s] + _rz(yaw_c * 0.55) @ np.array([float(shield_side_x), -0.045 - 0.045 * c, -0.84 * al])
                    p["hand_" + s] = hand
                    pole["arm_" + s] = (sh[s] + hand) / 2 + _rz(yaw_c * 0.55) @ np.array([0.24, 0.22, 0.0])
                else:
                    hand = sh[s] + Rc @ _rx(-2.0 * c) @ np.array([0.03, -0.27, -0.31])
                    p["hand_" + s] = hand
                    pole["arm_" + s] = (sh[s] + hand) / 2 + Rc @ np.array([0.2, 0.18, 0.0])
            elif s == "R" and bold_march:
                # Collected, confident empty right arm: athletic flexed elbow (~32..56 deg), never loose/floppy,
                # purposeful drive synced to opposite left leg
                sw = arm_swing * var["arm"](g) * 1.25
                phi = 4.5 + sw * c
                fwd = (0.5 + 0.5 * c) ** 1.5
                bend = 0.85 - 0.065 * fwd - 0.025 * (1.0 + c)
                hand = sh[s] + _rz(yaw_c) @ _rx(-phi) @ np.array([-0.05 + 0.025 * fwd, -0.05, -al * bend])
                hand = hand + np.array([0, -0.065 * fwd, 0.042 * fwd])
                p["hand_" + s] = hand
                pole["arm_" + s] = (sh[s] + hand) / 2 + _rz(yaw_c) @ np.array([-0.19, 0.27, 0.0])
            elif run:
                # running arms: elbow bent near 90 degrees, the forearm forward, the whole
                # arm swings from the shoulder, hands to about the hip and the chest
                sw = arm_swing * var["arm"](g) * (0.5 if (s == "R" and e["spear_R"]) else 1.0)
                # the upper arm swings more behind than in front; the elbow closes a little
                # as the hand comes forward, so the hand rises to the lower chest at most
                phi = -10.0 + sw * c
                ua = 0.48 * al
                du = _rz(yaw_c) @ _rx(-phi) @ np.array([lat * 0.5, 0.0, -1.0])
                # 0.33: + (was -): the elbow closes as the hand comes forward, as the note says
                df = _rz(yaw_c) @ _rx(-(phi + sp["elbow"] + 8.0 * c)) @ np.array([-lat * 1.2, 0.0, -1.0])
                elbow = sh[s] + ua * du / np.linalg.norm(du)
                hand = elbow + (al - ua) * df / np.linalg.norm(df)
                p["hand_" + s] = hand
                pole["arm_" + s] = elbow + _rz(yaw_c) @ np.array([lat * 2, 0.3, 0.0])
            else:
                sw = arm_swing * var["arm"](g) * (0.5 if (s == "R" and e["spear_R"]) else 1.0)
                # 0.27: the arm goes further behind the trunk than in front (about 25 deg back,
                # 15 forward at the hand; the upper arm 20 back, 8 forward, Murray 1967)
                sw = sw * ARM_SWING_GAIN * (ST.get("arm_R", 1.0) if s == "R" else 1.0)
                phi = ARM_SWING_MID + sw * c               # + forward
                fwd = (0.5 + 0.5 * c) ** 2                 # 0.27: smooth (max(phi, 0) had a kink)
                # elbow bends as the hand comes forward; 0.27: over the whole swing (it was
                # flat over the back half, so the rig's arm sat straight there and then bent)
                bend = ARM_BEND_BACK - 0.04 * fwd - 0.03 * (1.0 + c)
                if s == "R" and e["spear_R"]:
                    bend -= 0.07                           # carrying a pilum: elbow more bent
                hand = sh[s] + _rz(yaw_c) @ _rx(-phi) @ np.array([lat, -0.02, -al * bend])
                hand = hand + np.array([0, -0.05 * fwd, 0.03 * fwd])
                p["hand_" + s] = hand
                pole["arm_" + s] = (sh[s] + hand) / 2 + _rz(yaw_c) @ np.array([lat * 3, 0.25, 0.0])
            fp, R, on = feet[s]
            hip = hips + _rz(yaw_h) @ np.array([0.1 if s == "L" else -0.1, 0, 0])
            knee_out = (0.045 if s == "L" else -0.045) if bold_march else 0.0
            pole["leg_" + s] = (hip + fp) / 2 + _rz(toe_out[s]) @ np.array([knee_out, -0.36, 0])
        if in_place:
            back = np.array([0.0, -v * g * T, zline(-v * g * T)])
            p = {k: x - back for k, x in p.items()}
            pole = {k: x - back for k, x in pole.items()}
        # 0.27: the gaze is steadied, not frozen: the face keeps 60% of the nod and the roll
        # (a head locked to one direction read as a dead head on a moving body)
        look = _rz(gl) @ _rx(0.6 * nod) @ np.array([0.0, -1.0, -0.12 - (gnd["look_down"] if gnd else 0.0)])
        hup = _rz(gl) @ _ry(0.6 * roll_hd) @ np.array([0.0, 0.0, 1.0])
        if gnd and gnd["slope_deg"]:
            look = _rx(-gnd["slope_deg"]) @ look
        keys.append({"frame": f, "interp": "linear",
                     "label": _run_label(u, f > N, stance_f) if run else _walk_label(u, f > N),
                     "p": {k: _r3(x) for k, x in p.items()},
                     "q": {k: [round(float(x), 6) for x in v_] for k, v_ in q.items()},
                     "pole": {k: _r3(x) for k, x in pole.items()},
                     "orient": {"head": {"fwd": [round(float(x), 4) for x in look / np.linalg.norm(look)],
                                         "up": [round(float(x), 4) for x in hup]}}})
    d = aj.new_doc(fps=fps, frame_range=(1, N + 1), leg_length=0.9, name=name)
    d["q_space"] = "rest"
    d["keys"] = keys
    d["loop"] = True
    d["contacts"] = {"foot_" + s: _ranges(on_frames[s]) for s in "LR"}
    d["toe_roll"] = True                     # 0.25: the toes bend at push-off (animio.apply_pose)
    # 0.26: the hips point here is level with the hip joints (the clamp above puts the joints
    # there); a rig whose pelvis bone sits higher gets its trunk raised by the difference on
    # import (animjson.adapt_proportions), not legs 4-5 cm short and bent all the way
    # (0.28: stairs too; the foot behind the body is kept in reach after it leaves the tread)
    d["rig"]["hip_drop"] = 0.0
    d["walk"] = {"speed_mps": round(v, 4), "cycle_s": round(T, 4), "step_m": step_m,
                 "in_place": bool(in_place), "frames_per_cycle": n, "cycles": K,
                 "variation": float(variation), "seed": int(seed),
                 "gait": sp["name"], "froude": round(v * v / (9.81 * leg), 3), "running": run,
                 "duty_factor": round(stance_f, 3),
                 "hips_lowered_max_m": round(drop_max, 4),
                 "shield_carry": carry, "style": style,
                 "weapon_carry": weapon_carry, "arms": arms, "trunk_lean_deg": round(float(lean), 2),
                 # 0.38: how the feet were planned, so a transition plans its steps the same way
                 # (its edges then equal this cycle's frame 1 exactly, whatever the style)
                 "plan": {"fk": {k: (bool(x) if isinstance(x, bool) else float(x)) for k, x in fk.items()},
                          "feet_x": float(feet_x["L"]), "toe_out": float(toe_out["L"]),
                          "strike_ahead": float(strike_ahead), "reach": float(sp.get("reach", REACH))},
                 "midstance_reach": round(float(sp.get("reach", REACH)), 4)}
    if rf:
        d["walk"]["foot"] = [round(float(x), 4) for x in foot]
    if gnd:
        # what level design needs: on stairs, tread 0 is under the left foot of frame 1 and
        # each riser stands riser_ahead_m in front of a step's flat-foot point
        gout = {k: gnd[k] for k in ("kind", "mode", "slope_deg", "grade", "speed_ratio", "rise",
                                    "tread", "rise_signed") if k in gnd}
        if gnd["mode"]:
            gout["riser_ahead_m"] = 0.21 if gnd["mode"] == "up" else 0.16
            gout["first_step_y"] = round(-strike_ahead, 4)
        d["walk"]["ground"] = {k: (round(x, 4) if isinstance(x, float) else x) for k, x in gout.items()}
    d["rig"]["arm_length"] = al
    # 0.27: the spine keeps the rig's own rest curve; only the turn from these neutral offsets
    # is put on it (the chest point placed straight on a rig whose chest sits 6 cm further
    # back tipped the lower back forward under an upright chest: a hump and a hollow)
    d["spine_rest"] = {"chest": [float(x) for x in CHEST_OFF], "head": [float(x) for x in HEAD_OFF]}
    # 0.27: a walking elbow never locks straight (it stopped dead at 0 deg for half the step
    # and snapped to 20 deg in a frame); it eases toward this bend instead
    d["arm_bend_min"] = ARM_BEND_MIN
    _live.stamp(d, LV)
    if e["load_kg"] > 0:
        watts = _load.pandolf(body_kg, e["load_kg"], v, 100.0 * grade if not (gnd and gnd["mode"]) else 0.0, terrain)
        d["load"] = dict(e, kit=load if isinstance(load, str) else "custom",
                         metabolic_w=round(watts, 1),
                         breaths_per_min=round(_load.breaths_per_min(watts, body_kg), 1))
    kind = sp["name"] if sp["name"] != "walk" else ("relaxed walk" if not e["load_kg"] else "loaded walk")
    if e["load_kg"]:
        kind = kind.replace("relaxed ", "") if kind != "loaded walk" else kind
        kind = kind if kind.startswith("loaded") else "loaded " + kind
        kind += f" ({e['load_kg']} kg)"
    if gnd:
        kind += (f", stairs {gnd['mode']}" if gnd["mode"]
                 else f", {abs(gnd['slope_deg']):.0f} deg {'uphill' if gnd['slope_deg'] > 0 else 'downhill'}")
    d["note"] = (f"{kind}: "
                 f"{v:.2f} m/s, {60 / (T / 2):.0f} steps/min, step {step_m:.2f} m, "
                 f"{'in place (move the character at that speed)' if in_place else 'travelling -Y'}; "
                 f"loops (frame {N + 1} = frame 1)"
                 + (f", {K} cycles, no two steps alike" if variation > 0 and K > 1 else ""))
    return d


G = 9.81
LEG = 0.9
# gait presets by Froude number Fr = v^2 / (g * leg). People of any size walk alike at the
# same Fr (Alexander 1984); walking turns into running near Fr 0.5.
GAITS = {"walk": 0.145,      # relaxed, 1.13 m/s for a 0.9 m leg (the 0.17 walk)
         "brisk": 0.30,      # brisk walk, about 1.6 m/s
         "jog": 0.75,        # easy jog, about 2.6 m/s
         "combat_run": 3.6 ** 2 / (9.81 * 0.9),   # 0.38: running in kit, 3.6 m/s (3.4-3.8)
         "charge": 4.7 ** 2 / (9.81 * 0.9)}       # 0.38: the charge, 4.7 m/s (4.4-5.0)
FR_RUN = 0.5
# 0.44: the foot's landing on a run. strike_pitch = toes up at contact (deg, a negative value
# lands on the ball), flat_frac = share of the stance the foot takes to lower onto the ground.
# Heel: about 15 deg toes up and the foot flat by a third of the stance (2-3 frames at a combat
# run's 30 fps), so the heel-to-toe roll reads from the game camera.
FOOT_STRIKE = {"heel": {"strike_pitch": 15.0, "flat_frac": 0.33},
               "mid": {"strike_pitch": 5.0, "flat_frac": 0.12},
               "fore": {"strike_pitch": -8.0, "flat_frac": 0.22}}
# 0.38: what sets the armed runs apart from the jog (on top of the run branch of
# _speed_params): trunk lean 12-15 deg running in kit, 18-22 in the charge; a shorter
# stance and a higher knee drive in the charge; hips a little lower (a soldier runs
# "into" the ground with 20 kg on him). speed= inside the range keeps the style.
RUN_STYLE = {
    "combat_run": {"lean": 13.5, "lift": 0.24, "stance_add": -0.26, "h_mid": 0.975,
                   "h_low": 0.905, "arm_scale": 1.25, "range": (3.4, 3.8),
                   "lean_band": (12.0, 15.0)},
    "charge": {"lean": 20.0, "lift": 0.30, "lift_at": 0.30, "stance_add": -0.29,
               "h_mid": 0.97, "h_low": 0.895, "arm_scale": 1.35, "push_pitch": 48.0,
               "range": (4.4, 5.0), "lean_band": (18.0, 22.0)},
}
# 0.38: where a hand carries the kit on a run, from the chest point in the chest's frame
# (x to the left, -y forward, z up), metres for a 0.9 m leg. The shield is pressed to the
# body (it rides with the chest), the weapon kept in its own lane: off the knee and the shield.
RUN_SHIELD = {"side": np.array([0.24, -0.08, -0.22]),
              "front": np.array([0.08, -0.28, -0.12]),
              "shield_ram": np.array([0.04, -0.38, 0.02])}
RUN_WEAPON = {"gladius_low": np.array([-0.22, -0.14, -0.28]),
              "pilum_ready": np.array([-0.27, 0.14, 0.23]),
              "spear_mid": np.array([-0.18, -0.22, -0.20]),
              "shield_ram": np.array([-0.22, -0.10, -0.30]),       # the sword at the hip, to thrust
              "weapon_raised": np.array([-0.17, 0.12, 0.47])}      # over the right shoulder
RUN_POLE = {"gladius_low": np.array([-0.30, 0.25, 0.0]), "pilum_ready": np.array([-0.30, 0.05, -0.20]),
            "spear_mid": np.array([-0.30, 0.20, 0.0]), "shield_ram": np.array([-0.30, 0.25, 0.0]),
            "weapon_raised": np.array([-0.35, 0.05, -0.05])}


def _ground(slope, stairs, rise, tread):
    """0.23: what the ground does to the walk. None on level ground.
    Slope (degrees, + uphill): speed by Tobler's hiking function, v = 6 exp(-3.5 |s + 0.05|)
    km/h for a grade s (the fastest walk is on a gentle descent), softened to its square root
    for a road, mostly as shorter steps; uphill the trunk leans forward with the grade, the foot lands flatter and pushes
    harder (Leroux 2002, Lay 2006); downhill the trunk stays upright, the knees stay bent and
    the stance gets longer (braking). Stairs (McFadyen and Winter 1988, Riener 2002): one
    step per tread, about 90 steps a minute up and 100 down; up, the foot lands flat on the
    tread and the swing foot rises early to clear the nosing, the trunk leans forward; down,
    the toes land first and the heel lowers, the foot travels over the edge before it drops,
    the knees stay bent; on both the arms swing less and the eyes go down to the steps."""
    if stairs is None and not slope:
        return None
    if stairs is not None:
        if stairs not in ("up", "down"):
            raise ValueError("stairs: up | down")
        up = stairs == "up"
        g = {"kind": "stairs", "mode": stairs, "rise": float(rise), "tread": float(tread),
             "rise_signed": float(rise) if up else -float(rise),
             "grade": (1.0 if up else -1.0) * float(rise) / float(tread),
             "slope_deg": 0.0, "speed_ratio": None,
             "step": lambda sm, cs: (float(tread), 1.32 if up else 1.2),
             "stance_add": 0.02 if up else 0.0, "lean": 7.0 if up else 1.0,
             "arm_scale": 0.6, "lift_add": 0.02 if up else -0.02,
             "push_add": -22.0 if up else -14.0,
             "strike": (lambda sp_: -2.0) if up else (lambda sp_: -16.0),
             "h_drop": 0.01 if up else -0.06, "look_down": 0.45 if up else 0.7}
        if not up:
            g["flat_frac"] = 0.24 / 0.62             # the heel lowers slowly onto the tread
        return g
    th = float(slope)
    s = math.tan(math.radians(th))
    # Tobler's ratio to level ground, softened (square root): his function is for hiking
    # trails; on a road or a field slope people slow down about half as much
    r = (math.exp(-3.5 * abs(s + 0.05)) / math.exp(-3.5 * 0.05)) ** 0.5
    a = abs(th)
    up = th > 0
    return {"kind": "slope", "mode": None, "slope_deg": th, "grade": s, "speed_ratio": r,
            "step": lambda sm, cs: (sm * r ** 0.6, cs / r ** 0.4),   # mostly shorter steps
            "stance_add": 0.0 if up else 0.003 * a, "lean": 0.6 * th if up else -0.3 * a,
            "arm_scale": 1.0, "lift_add": 0.002 * a if up else 0.0,
            "push_add": 1.0 * a if up else 0.0,
            "strike": (lambda sp_: sp_ * max(0.25, 1.0 - a / 15.0)) if up else (lambda sp_: sp_),
            "h_drop": 0.0 if up else 0.004 * a, "look_down": 0.0}


def _ground_sp(sp, gnd):
    """The speed params (see _speed_params) changed by the ground (see _ground)."""
    step_m, cycle_s = gnd["step"](sp["step_m"], sp["cycle_s"])
    return dict(sp, step_m=step_m, cycle_s=cycle_s, stance_add=sp["stance_add"] + gnd["stance_add"],
                lean=sp["lean"] + gnd["lean"], arm_scale=sp["arm_scale"] * gnd["arm_scale"],
                lift=sp["lift"] + gnd["lift_add"], push_pitch=sp["push_pitch"] + gnd["push_add"],
                strike_pitch=gnd["strike"](sp["strike_pitch"]),
                flat_frac=gnd.get("flat_frac", sp["flat_frac"]),
                h_mid=sp["h_mid"] - gnd["h_drop"], h_low=sp["h_low"] - gnd["h_drop"],
                # 0.26: on a slope the standing knee keeps a little more bend (12 to 15 deg);
                # stairs keep the soft knee of 0.23 (the straight leg overreached the tread)
                reach=(0.984 if gnd["mode"] == "up" else WALK_REACH) if gnd["mode"]
                else min(sp.get("reach", REACH), 0.984))


def _speed_params(speed, gait, step_m, cycle_s):
    """Step length, timing and style for a speed, scaled from the relaxed walk.
    Stride follows Alexander's dynamic similarity, stride / leg = 2.3 Fr^0.3 (here as a ratio
    to the relaxed walk, so the 0.17 default stays the same). Walking: shorter stance share,
    more bob, wider arm swing as speed rises. Running (Fr > 0.5): duty factor about 0.38
    (flight between the steps), mid-foot strike, heel kick in the swing, the pelvis sinks into
    the stance, arms bent near 90 degrees, a few degrees more lean."""
    v0 = 2.0 * step_m / cycle_s
    fr0 = v0 * v0 / (G * LEG)
    if speed is None and gait is None:
        fr, name = fr0, "walk"
    elif speed is not None:
        fr = float(speed) ** 2 / (G * LEG)
        name = "jog" if fr > FR_RUN else ("brisk walk" if fr >= 0.25 else "walk")
        if gait in RUN_STYLE:                    # 0.38: the style of that run, at this speed
            name = gait                          # (api.walk checks the range in rig metres)
    else:
        if gait not in GAITS:
            raise ValueError(f"gait {gait!r}: one of {sorted(GAITS)}")
        fr = GAITS[gait]
        name = {"brisk": "brisk walk"}.get(gait, gait)
    v = math.sqrt(fr * G * LEG)
    run = fr > FR_RUN
    out = dict(name=name, run=run, froude=fr)
    if not run:
        k = (fr / fr0) ** 0.3 if fr0 > 0 else 1.0
        sm = step_m * k
        x = max(0.0, min(1.0, (v - v0) / 0.6))     # 0 at the relaxed walk, 1 at about 1.7 m/s
        out.update(step_m=sm, cycle_s=2.0 * sm / v, stance_add=-0.04 * x, lean=1.5 * x,
                   arm_scale=1.0 + 0.6 * x, strike_pitch=20.0 + 4.0 * x, push_pitch=36.0 + 6.0 * x,
                   lift=0.065 + 0.02 * x, flat_frac=0.12 / 0.62, rise_frac=0.40 / 0.62,
                   lift_at=0.27, lift_w=0.19, ahead=0.34 / (2 * 0.62 * 0.62),
                   h_mid=H_MID + 0.004 * x, h_low=H_LOW - 0.012 * x, turn=1.0 + 0.3 * x, elbow=0.0,
                   reach=WALK_REACH)
    else:
        sm = 0.5 * LEG * 2.3 * fr ** 0.3            # step = half the stride
        x = max(0.0, min(1.0, (fr - FR_RUN) / 0.5))
        out.update(step_m=sm, cycle_s=2.0 * sm / v, stance_add=-0.24 - 0.03 * x, lean=4.0 + 2.0 * x,
                   arm_scale=1.45 + 0.2 * x, strike_pitch=5.0, push_pitch=44.0, lift=0.20 + 0.06 * x,
                   flat_frac=0.12, rise_frac=0.52, lift_at=0.33, lift_w=0.17, ahead=0.42,
                   # 0.33: hips 6 cm higher (the knee sat at 44 deg on landing and 62 in the
                   # stance, a crouched run; now about 32 and 45, Novacheck 1998) and the
                   # elbow at 95 here, which the rig's arm reads as 83 to 88 deg (it was 44)
                   h_mid=0.975, h_low=0.905, turn=1.3, elbow=95.0, reach=REACH)
        if name in RUN_STYLE:
            out.update({k: v_ for k, v_ in RUN_STYLE[name].items() if k not in ("range", "lean_band")})
    return out


def _run_label(u, last, stance):
    if last:
        return "loop"
    for at, lab in ((0.0, "L strike"), (0.5 * stance, "L mid-stance"), (stance, "L toe off"),
                    (0.5, "R strike"), (0.5 + 0.5 * stance, "R mid-stance"),
                    (0.5 + stance - 1.0 if stance > 0.5 else (0.5 + stance) % 1.0, "R toe off")):
        if abs(u - at) < 0.5 / 33:
            return lab
    return ""


def _variation(K, amount, seed):
    """Step-to-step variation that still loops over K cycles. amount 1 = natural: stride
    time varies about 2 % (healthy adults, Hausdorff et al. 1995), step width about 1 cm,
    step length about 1.5 cm, toe-out about 2 degrees; arm swing, sway, bob and pelvis turn
    drift by about 10 %, the head looks around a few degrees. Slow changes are larger than
    fast ones (amplitude ~ 1/sqrt(frequency), the long-range correlated drift of real
    walking), and every curve repeats after K cycles."""
    a = float(amount)
    rng = np.random.default_rng(seed)
    flat = lambda g: 0.0
    one = lambda g: 1.0
    if a <= 0 or K < 2:
        return {"warp": lambda gr: gr, "sway": one, "bob": one, "yaw": one, "arm": one,
                "shift": flat, "lean": flat, "glance": flat,
                "step": {s: [(0.0, 0.0, 0.0)] * K for s in "LR"}}
    ks = range(1, min(K, 4) + 1)

    def drift(sd):
        ph = rng.uniform(0, 2 * math.pi, len(ks))
        amp = rng.normal(0, 1, len(ks)) / np.sqrt(list(ks))
        amp *= sd / max(1e-9, math.sqrt(0.5 * float(np.sum(amp ** 2))))   # rms = sd
        return lambda g: float(sum(A * math.sin(2 * math.pi * k * g / K + p)
                                   for A, k, p in zip(amp, ks, ph)))

    rate = drift(0.02 * a)                   # d(phase)/d(time) - 1
    # integrate the rate into a warp gr -> g that keeps g(0) = 0 and g(K) = K
    m = 64 * K
    grid = np.linspace(0, K, m + 1)
    dg = np.array([1.0 + max(-0.3, min(0.3, rate(x))) for x in grid])
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (dg[1:] + dg[:-1]) * (K / m))])
    cum *= K / cum[-1]
    warp = lambda gr: float(np.interp(gr, grid, cum))
    mods = {name: (lambda f: (lambda g: 1.0 + f(g)))(drift(sd))
            for name, sd in (("sway", 0.10 * a), ("bob", 0.08 * a), ("yaw", 0.10 * a),
                             ("arm", 0.12 * a))}
    steps = {s: [(rng.normal(0, 0.008 * a), rng.normal(0, 2.0 * a), rng.normal(0, 0.012 * a))
                 for _ in range(K)] for s in "LR"}
    return dict(mods, warp=warp, shift=drift(0.004 * a), lean=drift(0.8 * a),
                glance=drift(4.0 * a), step=steps)


def _walk_label(u, last):
    if last:
        return "loop"
    for at, lab in ((0.0, "L heel strike"), (0.12, "L stance"), (0.31, "L mid-stance"),
                    (0.5, "R heel strike"), (0.62, "L toe off"), (0.81, "R mid-stance")):
        if abs(u - at) < 0.5 / 33:
            return lab
    return "walk"


def _ranges(frames):
    out = []
    for f in frames:
        if out and f == out[-1][1] + 1:
            out[-1][1] = f
        else:
            out.append([f, f])
    return out


def _live_hands(keys, k):
    """0.28: the hands' drift around their loop mean times k (0 = still in space, 1 = as the
    trunk carries them, 2 = twice that: the arms swing against the trunk)."""
    for s_ in ("hand_L", "hand_R"):
        P = [np.asarray(key["p"][s_], float) for key in keys if s_ in key.get("p", {})]
        if not P:
            continue
        mean = np.mean(P, axis=0)
        for key in keys:
            if s_ in key.get("p", {}):
                v = np.asarray(key["p"][s_], float)
                key["p"][s_] = [round(float(x), 5) for x in mean + (v - mean) * k]


def make_breath(style="ease", seconds=8.0, fps=30, pose=None, arm_length=None,
                shoulder_offset=None, intensity=1.0, name=None, load=None, body_kg=70.0,
                exertion=None, spring=1.0, live=None):
    """A breathing stance that loops. style "ease" builds its own at-ease pose; "guard"
    needs `pose` (a library pose, e.g. poses_legionary.json "guard").
    load: a kit (core.load); its weight bends the trunk and lowers the hips.
    exertion 0..1: 0 rested, 1 just after a forced march in that kit. With load or exertion
    given, the breathing rate comes from the Pandolf metabolic estimate (rounded to a whole
    number of breaths per loop) and the breaths get deeper with exertion.
    spring (0.24, 0 = off): the legs work too. The weight moves from leg to leg and stays a
    while on each (at ease: off the standing leg toward the middle and back; on guard: between
    the front and the back foot), the pelvis dips while it moves, and the knees give a little
    all the time (slow at ease, about once a second on guard, deeper when tired); the chest,
    head follow the pelvis a moment later. With spring on (0.25) the shoulders do not shrug on
    their own: the trunk breathes as one piece and the arms and hands move with it."""
    al = float(arm_length or ARM_LENGTH)
    so = {s: np.asarray((shoulder_offset or SHOULDER_OFFSET)[s], float) for s in "LR"}
    n = int(round(seconds * fps))
    LV = _live.parse(live)                   # 0.28: liveliness sliders (core/live.py)
    a = float(intensity) * LV["trunk"]
    kp = LV["pelvis"]
    e = _load.effects(load, body_kg)
    lean, side, hfwd = e["trunk_lean_deg"], e["side_bend_deg"], e["head_forward_deg"]
    bpm = None
    if load is not None or exertion is not None:
        x = float(exertion or 0.0)
        w_rest = _load.pandolf(body_kg, e["load_kg"], 0.0)
        w_march = _load.pandolf(body_kg, e["load_kg"], 1.6)
        bpm = _load.breaths_per_min(w_rest + x * (w_march - w_rest) * 1.6, body_kg)
        if style == "guard":
            bpm += 6.0                          # a fighter facing the enemy breathes faster
        n_br = max(1, int(round(bpm * seconds / 60.0)))
        T_br = seconds / n_br
        a *= 1.0 + 0.8 * x
    elif style == "ease":
        T_br, n_br = seconds / 2.0, 2          # two slow breaths per loop (4 s each at 8 s)
    else:
        T_br, n_br = seconds / 5.0, 5          # a fighter breathes fast
    keys = []
    sp_ = float(spring or 0.0)
    ae = 1.0 + 0.8 * float(exertion or 0.0)

    def hold(x, k=2.2):                      # -1..1, stays near the ends: weight held on a leg
        return math.tanh(k * math.sin(x)) / math.tanh(k)

    if style == "ease":
        nb, nb2, n_ws = max(1, int(round(0.4 * seconds))), max(2, int(round(0.9 * seconds))), 1
        amp = (0.003, 0.0015, 0.005)
    else:
        nb, nb2, n_ws = max(1, int(round(0.9 * seconds))), max(2, int(round(1.9 * seconds))), 2
        amp = (0.004, 0.002, 0.006)

    def bounce0(ph_):                        # how far the pelvis sinks (m), >= 0
        ws_ = hold(n_ws * ph_ - 0.4)
        return sp_ * ae * (amp[0] * (0.5 + 0.5 * math.sin(nb * ph_)) + amp[1] * (0.5 + 0.5 * math.sin(nb2 * ph_ + 1.3))
                           + amp[2] * (1.0 - abs(ws_)))
    b_mean = float(np.mean([bounce0(2 * math.pi * i / 64.0) for i in range(64)]))
    ks = min(kp, 1.0) + 0.5 * max(kp - 1.0, 0.0)     # 0.28: the weight shift grows slowly

    def bounce(ph_):                         # 0.28: the pelvis slider scales the sink about its
        return b_mean + (bounce0(ph_) - b_mean) * kp if kp < 1.0 else bounce0(ph_) * kp   # mean below 1
    if style == "guard":
        from . import stance
        base = stance.plant(pose, crouch=stance.GUARD_CROUCH)
        P0 = {k: np.asarray(v, float) for k, v in base["p"].items()}
        Q0 = {k: np.asarray(v, float) for k, v in (base.get("pole") or {}).items()}
        if "shoulder_L" not in P0:
            for s in "LR":
                P0["shoulder_" + s] = P0["chest"] + so[s]
        if "head" not in P0:
            P0["head"] = P0["chest"] + HEAD_OFF
    for f in range(1, n + 2):
        u = ((f - 1) % n) / float(n)
        ph = 2 * math.pi * u
        # breath: in is quicker than out (a skewed sine), held a moment at the bottom
        b = math.sin(ph * n_br - 0.25 * math.sin(ph * n_br))
        inhale = 0.5 * (1 + b)
        sway = math.sin(ph)                                   # one slow weight drift per loop
        sway2 = math.sin(2 * ph + 1.0)
        ws = hold(n_ws * ph - 0.4)
        if style == "ease":
            hips = np.array([-0.04 + 0.008 * sway, 0.006 * sway2, 0.0])
            if sp_:                          # off the right leg toward the middle and back
                hips[0] = -0.04 + (1 - sp_) * 0.008 * sway + sp_ * 0.016 * ws * ks
            fL, fR = np.array([0.14, -0.09, SOLE]), np.array([-0.10, 0.03, SOLE])
            # the right leg nearly straight (weight on it); the left, closer under the hip,
            # gets a soft knee
            zr = []
            for ft, side, k_ in ((fL, 0.1, REACH), (fR, -0.1, 0.955)):
                dxy = ft[:2] - (hips[:2] + np.array([side, 0]))
                L = 0.9 * k_
                zr.append(ft[2] + ANKLE + math.sqrt(max(L * L - dxy.dot(dxy), 0.0)))
            hips[2] = min(zr) - 0.006 * inhale - 0.5 * e["pelvis_drop_m"]
            hips[2] -= EASE_CROUCH            # 0.28: soft knees, not both locked at the top of the breath
            if sp_:
                hips[2] -= bounce(ph)
            Rt = _ry(-side) @ _rx(0.6 * lean)           # a standing soldier leans less than a walking one
            ch = hips + np.array([0.015, 0.0, 0.0]) + Rt @ (CHEST_OFF + np.array([0.0, -0.004 * inhale * a, 0.018 * inhale * a]))
            if sp_:                          # the chest follows the pelvis a moment later
                ch = ch + np.array([0.0, 0.0, bounce(ph) - 0.9 * bounce(ph - 0.5)])
            Rh = _rz(4.0 + 1.0 * sway * ks) @ _ry(4.0 - sp_ * 2.5 * ws * ks) @ _rx(-2.0 + 0.15 * lean)    # hip out over the right leg
            Rc = _rz(-3.0 + 0.6 * sway) @ _ry(-2.5 - side) @ _rx(0.5 + 0.6 * lean - 1.5 * inhale * a)
            if sp_:                          # the shoulders ride on the chest, no shrug of their own
                sh = {s: ch + Rc @ so[s] for s in "LR"}
            else:
                sh = {s: ch + Rc @ so[s] + np.array([0, 0.004 * inhale, 0.014 * inhale * a]) for s in "LR"}
            p = {"hips": hips, "chest": ch, "shoulder_L": sh["L"], "shoulder_R": sh["R"],
                 "foot_L": fL, "foot_R": fR}
            p["head"] = ch + _rz(-1.5 + 2.0 * LV["head"] * math.sin(ph + 0.6)) @ _rx(NECK_PITCH_STAND + 0.6 * (lean + hfwd)) @ (HEAD_OFF + np.array([0.0, 0.0, 0.004 * inhale]))
            pole = {}
            for s in "LR":
                lat = 0.05 if s == "L" else -0.05
                if s == "L" and e["shield_L"]:
                    # at ease with the scutum: arm a little forward, elbow soft, the shield's
                    # rim resting on the ground by the left foot
                    hand = sh[s] + Rc @ np.array([0.06, -0.12, -al * 0.86]) + np.array([0, 0, 0.012 * inhale])
                else:
                    hand = sh[s] + Rc @ np.array([lat, -0.04, -al * 0.93]) + np.array([0, 0, 0.012 * inhale])
                if sp_:                      # the arms move with the trunk: the hand is fixed in the chest frame
                    off = np.array([0.06, -0.12, -al * 0.86]) if (s == "L" and e["shield_L"]) else np.array([lat, -0.04, -al * 0.93])
                    hand = sh[s] + Rc @ off
                p["hand_" + s] = hand
                pole["arm_" + s] = (sh[s] + hand) / 2 + Rc @ np.array([lat * 3, 0.25, 0])
                hip = hips + _rz(4.0) @ np.array([0.1 if s == "L" else -0.1, 0, 0])
                pole["leg_" + s] = (hip + p["foot_" + s]) / 2 + np.array([0.06 if s == "L" else -0.04, -0.35, 0])
            q = {"hips": _quat(Rh), "chest": _quat(Rc),
                 "foot_L": _quat(_rz(10.0)), "foot_R": _quat(_rz(-14.0))}
            look = np.array([0.08 * LV["head"] * math.sin(ph + 0.6), -1.0, -0.06])
        else:
            dh = a * np.array([0.012 * sway, 0.006 * sway2, -0.006 * inhale]) + np.array([0, 0, -0.5 * e["pelvis_drop_m"]])
            dc = dh * 0.8 + a * np.array([0, -0.006 * inhale, 0.016 * inhale])
            if sp_:                          # rocks between the front and the back foot
                fv = (P0["foot_L"] - P0["foot_R"])[:2]
                fv = fv / max(1e-9, np.linalg.norm(fv))
                shift = (np.array([fv[0], fv[1], 0.0]) * 0.022 * ws + np.array([0.006 * math.sin(ph + 0.8), 0.0, 0.0])) * ks
                dh0 = a * np.array([(1 - sp_) * 0.012 * sway, (1 - sp_) * 0.006 * sway2, -0.006 * inhale]) \
                    + np.array([0, 0, -0.5 * e["pelvis_drop_m"]]) + sp_ * shift
                dh = dh0 + np.array([0.0, 0.0, -bounce(ph)])
                dc = dh0 * 0.8 + np.array([0.0, 0.0, -0.9 * bounce(ph - 0.5)]) + a * np.array([0, -0.006 * inhale, 0.016 * inhale])
            p = {}
            if sp_:                          # the trunk breathes as one piece: chest, shoulders, arms and
                c0 = P0["chest"]             # hands move together, the chest opening up on the in-breath
                Rb = _rx(-2.0 * inhale * a)
                for k, v in P0.items():
                    if k.startswith("foot"):
                        p[k] = v
                    elif k == "hips":
                        p[k] = v + dh
                    elif k == "head":
                        p[k] = v + dc * 0.7
                    elif k in ("chest", "shoulder_L", "shoulder_R") or k.startswith("hand"):
                        p[k] = c0 + dc + Rb @ (v - c0)
                    else:
                        p[k] = v
                pole = {k: (v + dh * 0.5 if k.startswith("leg") else c0 + dc + Rb @ (v - c0)) for k, v in Q0.items()}
            for k, v in (P0.items() if not sp_ else ()):
                if k.startswith("foot"):
                    p[k] = v
                elif k == "hips":
                    p[k] = v + dh
                elif k in ("chest", "shoulder_L", "shoulder_R"):
                    p[k] = v + dc + (np.array([0, 0, 0.006 * inhale * a]) if k != "chest" else 0)
                elif k == "head":
                    p[k] = v + dc * 0.7
                elif k.startswith("hand"):
                    p[k] = v + dc * 0.8
                else:
                    p[k] = v
            if not sp_:
                pole = {k: (v + dh * 0.5 if k.startswith("leg") else v + dc) for k, v in Q0.items()}
            q = {}
            # 0.28: a slow look around, only with the head slider above 1
            look = np.array([0.05 * max(LV["head"] - 1.0, 0.0) * math.sin(ph + 0.6), -1.0, -0.05])
        key = {"frame": f, "interp": "linear", "label": "in" if b > 0 else "out",
               "p": {k: _r3(x) for k, x in p.items()},
               "pole": {k: _r3(x) for k, x in pole.items()},
               "orient": {"head": {"fwd": [round(float(x), 4) for x in look / np.linalg.norm(look)],
                                   "up": [0.0, 0.0, 1.0]}}}
        if q:
            key["q"] = {k: [round(float(x), 6) for x in v] for k, v in q.items()}
        keys.append(key)
    d = aj.new_doc(fps=fps, frame_range=(1, n + 1), leg_length=0.9,
                   name=name or f"stance_{style}_breath")
    d["q_space"] = "rest"
    d["keys"] = keys
    d["loop"] = True
    d["contacts"] = {"foot_L": [[1, n + 1]], "foot_R": [[1, n + 1]]}
    d["breath"] = {"style": style, "period_s": round(T_br, 3), "breaths_per_loop": n_br}
    if LV["arms"] != 1.0:
        _live_hands(keys, LV["arms"])
    _live.stamp(d, LV)
    # 0.28: the spine keeps the rig's rest curve in a stance too (as in the walk since 0.27)
    d["spine_rest"] = {"chest": [float(x) for x in CHEST_OFF], "head": [float(x) for x in HEAD_OFF],
                       "lift": 1.0}       # the breath's chest lift carries the shoulders and hands
    # 0.28: the hips point is level with the hip joints here too (as in the walk since 0.26):
    # a rig whose pelvis bone sits higher gets its trunk raised on import, not legs 4-5 cm short
    d["rig"]["hip_drop"] = 0.0
    if sp_:
        d["breath"]["spring"] = {"amount": sp_, "knee_cycles_per_loop": nb, "weight_shifts_per_loop": n_ws,
                                 "max_sink_m": round(sp_ * ae * sum(amp), 4)}
    if bpm is not None:
        d["breath"]["target_breaths_per_min"] = round(bpm, 1)
        d["breath"]["exertion"] = float(exertion or 0.0)
    if e["load_kg"] > 0:
        d["load"] = dict(e, kit=load if isinstance(load, str) else "custom")
    d["rig"]["arm_length"] = al
    d["note"] = (f"{style} stance, breathing every {T_br:.1f} s, loops over {seconds:.0f} s "
                 f"(frame {n + 1} = frame 1)")
    return d
