"""0.18: carried load (kit) and what it does to a walk and a stance (no Blender needed).

A kit is a list of items, each with a mass and where it sits on the body. effects() turns a
kit into small, explainable changes to the gait and posture, fitted to load-carriage studies
on soldiers (trends and rough sizes; the exact slopes are this module's own fit, tuned by eye):

  - the trunk leans forward with weight on the back: about 10 degrees by 15-25 % of body
    weight in a pack (Majumdar et al. 2010); armour worn close to the body leans far less;
  - the head goes forward with the trunk (craniovertebral angle drops, Attwells et al. 2006);
  - the knee is more bent at heel strike and the pelvis rides lower (knee range +4 degrees
    from 8 to 50 kg, Attwells et al. 2006);
  - the foot is on the ground longer (more double support) and the steps get a little
    shorter and quicker;
  - a heavy object in one hand bends the trunk away from it and stops that arm swinging;
  - breathing follows the metabolic rate, estimated with the Pandolf equation
    (Pandolf et al. 1977):
        M = 1.5 W + 2.0 (W + L)(L / W)^2 + eta (W + L)(1.5 V^2 + 0.35 V G)   [watts]
    W body kg, L load kg, V m/s, G grade %, eta terrain (1.0 road, 1.1 dirt road,
    1.2 light brush, 1.5 heavy brush, 2.1 loose sand).

Masses of the Roman kit are reconstruction estimates, not finds: change them freely.
"""
import math

# where: torso (worn, close to the centre of mass), back (pack), head, belt, hand_L, hand_R
ITEMS = {
    "lorica_hamata": {"kg": 10.0, "where": "torso"},
    "galea": {"kg": 2.0, "where": "head"},
    "scutum": {"kg": 8.0, "where": "hand_L"},
    "gladius": {"kg": 1.5, "where": "belt"},
    "pugio": {"kg": 0.5, "where": "belt"},
    "pilum": {"kg": 2.5, "where": "hand_R"},
    "caligae": {"kg": 1.5, "where": "feet"},
    "sarcina": {"kg": 16.0, "where": "back"},     # marching pack on the furca
    "scutum_slung": {"kg": 8.0, "where": "back"},  # on the march the shield rode on the back
}

KITS = {
    "none": [],
    "tunic": ["caligae"],
    "armour": ["lorica_hamata", "galea", "gladius", "pugio", "caligae"],
    "battle": ["lorica_hamata", "galea", "scutum", "gladius", "pugio", "pilum", "caligae"],
    "march": ["lorica_hamata", "galea", "scutum_slung", "gladius", "pugio", "pilum", "caligae", "sarcina"],
}

TERRAIN = {"road": 1.0, "dirt": 1.1, "light_brush": 1.2, "heavy_brush": 1.5, "bog": 1.8,
           "sand": 2.1, "snow_15cm": 2.5}


def kit_items(kit):
    """kit: a KITS name, a list of ITEMS names, or a list/dict of {"kg", "where"}."""
    if kit is None:
        return []
    if isinstance(kit, str):
        if kit not in KITS:
            raise ValueError(f"unknown kit {kit!r}; known: {sorted(KITS)}")
        kit = KITS[kit]
    if isinstance(kit, dict):
        kit = list(kit.values())
    out = []
    for it in kit:
        if isinstance(it, str):
            out.append(dict(ITEMS[it], name=it))
        else:
            out.append(dict(it))
    return out


def pandolf(body_kg, load_kg, speed_mps, grade_pct=0.0, terrain=1.0):
    """Metabolic rate in watts (Pandolf 1977). terrain: eta or a TERRAIN name."""
    W, L, V, G = float(body_kg), float(load_kg), float(speed_mps), float(grade_pct)
    eta = TERRAIN[terrain] if isinstance(terrain, str) else float(terrain)
    return 1.5 * W + 2.0 * (W + L) * (L / W) ** 2 + eta * (W + L) * (1.5 * V * V + 0.35 * V * G)


def breaths_per_min(watts, body_kg):
    """Rule of thumb: about 12 breaths/min at rest (~1.5 W/kg) rising to about 30 at hard
    work (~8 W/kg)."""
    wk = watts / float(body_kg)
    return 12.0 + 18.0 * min(1.0, max(0.0, (wk - 1.5) / 6.5))


def effects(kit=None, body_kg=70.0):
    """Gait and posture changes for a kit. Everything is 0 / 1x for no kit."""
    items = kit_items(kit)
    W = float(body_kg)
    by = {}
    for it in items:
        by[it["where"]] = by.get(it["where"], 0.0) + float(it["kg"])
    total = sum(by.values())
    r = total / W                                   # load as a fraction of body mass
    back = by.get("back", 0.0) / W
    torso = by.get("torso", 0.0) / W
    hand_L, hand_R = by.get("hand_L", 0.0), by.get("hand_R", 0.0)
    # forward lean: a pack pulls the trunk over the feet; armour and a shield held in front
    # far less (shield in front even balances a little)
    lean = 35.0 * back + 12.0 * torso + 6.0 * r
    lean = min(lean, 18.0)
    side = max(-8.0, min(8.0, 0.55 * (hand_L - hand_R)))   # + = load on the left -> bend right
    e = {
        "load_kg": round(total, 2), "body_kg": W, "load_frac": round(r, 3),
        "by_place_kg": {k: round(v, 2) for k, v in sorted(by.items())},
        "trunk_lean_deg": round(lean, 2),
        "head_forward_deg": round(0.5 * lean, 2),
        "side_bend_deg": round(side, 2),             # trunk bends away from the heavier hand
        "pelvis_drop_m": round(min(0.035, 0.045 * r), 4),      # rides lower, knees softer
        "strike_knee_m": round(min(0.03, 0.04 * r), 4),       # extra dip at weight acceptance
        "stance_frac": round(min(0.68, 0.62 + 0.07 * r), 3),  # longer on the ground
        "step_scale": round(max(0.85, 1.0 - 0.12 * r), 3),
        "speed_scale": round(max(0.85, 1.0 - 0.08 * r), 3),
        "arm_swing_scale": round(max(0.35, 1.0 - 0.9 * torso - 0.6 * back), 3),
        "shield_L": hand_L >= 4.0,                     # a held shield: that arm carries, not swings
        "spear_R": 1.0 <= hand_R < 4.0,
        "sway_scale": round(1.0 + 0.5 * r, 3),
        "push_pitch_add": round(8.0 * r, 2),           # stronger push-off
        "strike_pitch_scale": round(max(0.7, 1.0 - 0.5 * r), 3),   # flatter heel strike
    }
    return e
