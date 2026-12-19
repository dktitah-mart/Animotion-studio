"""Stance variants (Cascadeur Lite 0.57, their spec 053 item 0.54): one stance, several men.

A unit of 40 must not stand in one pose. From a stance loop (guard, guard_tired50/100, the cultures'
guards) this writes N variants (default 3) by small, physical changes:

  weight    the hips 3-6 cm forward over the front foot or back over the rear one (the feet stay
            planted; straight forward or back, not sideways into the neighbour's room)
  feet      the stance lengthened or shortened up to 10 % front to back about its middle (the legs
            re-solved; not sideways, where the neighbour stands)
  shield    the board up or down up to 5 cm (the shoulder) and tilted up to 4 deg (the fist, or the
            forearm under an aspis); no shield (archer, slinger): the free hand instead
  sword     the weapon hand up or down up to 4 cm (the shoulder)
  torso     the chest turned up to 5 deg (Spine, Spine2), the head turned back half of it
  head      one glance of up to 10 deg to the side through the middle of the loop, gone at the ends
            (the 0.55 head gate holds at the loop's first and last frame)
  breath    the source loop started up to 6 % off its first frame, its breaths sped up or held back
            inside the loop (warp), its swing scaled 0.85-1.2, its period 0.94-1.08 (the variants of a
            unit do not breathe in step)

The changes are the same on every frame (the glance aside), so the loop still closes. The game cuts
from any variant into any strike with a short crossfade, so at the loop's first frame the hands stay
within 8 cm and the feet within 10 cm of the stance it varies: when a variant comes out wider, all
its changes are scaled down together until it fits (with a 10 % margin).

Each variant names its own first frame as its base pose (saved to the pose library as <base>_v<i>,
so the loop's ends are checked to 1 mm) and the stance it varies in extras.variant; the pack check
(CHECK_VERSION 6) measures the hands and feet against that stance.

    python hastatus_anim_pack/scripts/stance_variants.py [--units roman,gaul,...] [--n 3]

roman: guard, guard_tired50, guard_tired100 -> guard_v1..3, guard_tired50_v1..3, guard_tired100_v1..3.
The Roman bodies (mh_roman_1/2/3: hastatus, princeps, triarius, velite) share the skeleton and the
clips, so the Roman variants serve all of them. Cultures: <culture>/guard -> <culture>/guard_v1..3.
"""
import os
import sys
import json
import math

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "cultures_anim_pack", "scripts"))
import build_hastatus_relaxed as R  # noqa: E402
import build_hastatus_charge as C  # noqa: E402
import build_hastatus_fatigue as F  # noqa: E402
from build_hastatus_relaxed import B, G, X, Y, Z, gp, copy_loc, rotw, plant_feet, feet_of  # noqa: E402
import culture_kit as K  # noqa: E402
from cascadeur_lite import poses  # noqa: E402

FPS = 30
HC = os.path.join(REPO, "hastatus_anim_pack", "clips_glb")
CC = os.path.join(REPO, "cultures_anim_pack", "clips_glb")
HPREV = os.path.join(REPO, "hastatus_anim_pack", "previews")
CPREV = os.path.join(REPO, "cultures_anim_pack", "previews")
HI = B.names["Hips"]
HAND_LIM, FOOT_LIM, MARGIN = 0.08, 0.10, 0.9
TMP = os.path.join("/tmp", "stance_variants")
os.makedirs(TMP, exist_ok=True)
CUR_VARIANT = {}
CULTURES = ("libyan", "hoplite", "gaul", "iberian", "archer", "slinger")
FOREARM_SHIELDS = ("aspis",)

# one row per variant: weight (m, + towards the front foot), spread (+ wider), shield (m up, deg tilt),
# sword (m up), torso (deg, + to his left), glance (deg, + to his left), phase (of the loop),
# swing, period
TABLE = [
    dict(weight=+0.045, spread=+0.08, shield=(+0.040, +3.0), sword=-0.030, torso=+4.0, glance=-10.0,
         phase=+0.05, warp=+0.12, swing=1.20, period=1.08),
    dict(weight=-0.040, spread=-0.08, shield=(-0.040, -4.0), sword=+0.035, torso=-4.0, glance=+9.0,
         phase=-0.05, warp=-0.12, swing=0.85, period=0.94),
    dict(weight=+0.060, spread=-0.05, shield=(+0.020, -3.0), sword=+0.040, torso=+2.5, glance=+7.0,
         phase=+0.03, warp=-0.08, swing=1.10, period=1.00),
    dict(weight=-0.030, spread=+0.10, shield=(-0.050, +4.0), sword=-0.040, torso=-5.0, glance=-8.0,
         phase=-0.03, warp=+0.10, swing=0.90, period=1.04),
    dict(weight=+0.035, spread=+0.03, shield=(+0.050, +2.0), sword=+0.020, torso=-2.0, glance=+10.0,
         phase=+0.06, warp=-0.10, swing=1.15, period=0.97),
]


def _ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def at(g, name):
    return g[B.names[name]][:3, 3]


ARMS = {"L": ("LeftArm", "LeftForeArm_d", "LeftHand_d"), "R": ("RightArm", "RightForeArm", "RightHand_d")}


def place_hand(loc, side, T):
    """Two-bone arm IK: the wrist (Hand_d) on T's position, the fist turned to T's rotation; the elbow
    stays in the plane of its current bend."""
    u, k, h = ARMS[side]
    g = G(loc)
    iu, ik, ih = B.names[u], B.names[k], B.names[h]
    S, E, W = g[iu][:3, 3], g[ik][:3, 3], g[ih][:3, 3]
    l1, l2 = np.linalg.norm(E - S), np.linalg.norm(W - E)
    d_vec = T[:3, 3] - S
    d = float(np.clip(np.linalg.norm(d_vec), abs(l1 - l2) + 1e-4, l1 + l2 - 1e-6))
    uu = gp._n(d_vec)
    pole = (E - S) - ((E - S) @ uu) * uu
    if np.linalg.norm(pole) < 0.005:
        pole = -Y - (-Y @ uu) * uu
    vv = gp._n(pole)
    ca = float(np.clip((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d), -1, 1))
    En = S + l1 * (ca * uu + math.sqrt(max(0.0, 1 - ca * ca)) * vv)
    poses._set_global_rot(B, loc, g, iu, gp.quat_mat(gp._arc(gp._n(E - S), gp._n(En - S))) @ gp._ortho(g[iu][:3, :3]))
    g = G(loc)
    E2, W2 = g[ik][:3, 3], g[ih][:3, 3]
    poses._set_global_rot(B, loc, g, ik, gp.quat_mat(gp._arc(gp._n(W2 - E2), gp._n(S + d * uu - E2))) @ gp._ortho(g[ik][:3, :3]))
    g = G(loc)
    poses._set_global_rot(B, loc, g, ih, gp._ortho(T[:3, :3]))
    return loc


def swing(base, Lk, a):
    """The pose Lk with its departure from `base` scaled by a (rotations by quaternion, a > 1 a little
    past the pose)."""
    out = copy_loc(Lk)
    for i in range(len(out)):
        t0, q0 = np.asarray(base[i][0], float), np.asarray(base[i][1], float)
        t1, q1 = np.asarray(Lk[i][0], float), np.asarray(Lk[i][1], float)
        out[i][0] = t0 + a * (t1 - t0)
        if float(np.dot(q0, q1)) < 0:
            q1 = -q1
        q = q0 + a * (q1 - q0)
        out[i][1] = q / np.linalg.norm(q)
    return out


def front_rear(g):
    fl, fr = at(g, "LeftFoot"), at(g, "RightFoot")
    return ("L", "R") if fl[2] >= fr[2] else ("R", "L")


def vary(src, row, s, items):
    """The variant of the loop `src` (locals, last frame == first) by `row`, its static changes scaled
    by s. items: the props shown (which hand holds the shield, or none)."""
    P = len(src) - 1
    base = src[0]
    gb = G(base)
    front, rear = front_rear(gb)
    fpos = {"L": at(gb, "LeftFoot"), "R": at(gb, "RightFoot")}
    # front to back only: the front foot is also out to the side, and the man's room in the line is
    # the neighbour's too
    axis = np.array([0.0, 0.0, 1.0 if fpos[front][2] >= fpos[rear][2] else -1.0])
    P2 = int(round(P * row["period"]))
    shield = next((it for it in items if it in ("scutum", "thureos", "iber_scutum", "aspis")), None)
    out = []
    info = {}
    for j in range(P2 + 1):
        # the breath: the source started a little off its first frame (the guard's own loop moves the
        # hands up to ~8 cm away from it mid-loop, so the start can only move a few frames), its
        # breaths sped up or held back inside the loop (warp), and the loop longer or shorter
        x = j / P2
        u = (row["phase"] * P + x * P + row["warp"] * P / (2 * math.pi) * math.sin(2 * math.pi * x)) % P
        L = swing(base, F.sample(src, u, loop=True), 1.0 + (row["swing"] - 1.0) * s)
        # the feet: where the source puts them, spread about their middle
        feet = feet_of(F.sample(src, u, loop=True))
        mid = 0.5 * (feet["L"][:3, 3] + feet["R"][:3, 3])
        for sd in ("L", "R"):          # along the stance's depth (front foot to rear foot): wider
            d = feet[sd][:3, 3] - mid      # sideways would take the neighbour's room
            feet[sd][:3, 3] = feet[sd][:3, 3] + row["spread"] * s * float(d @ axis) * axis
        # the hands where the stance holds them, before the body moves under them
        g0 = G(L)
        hands = {sd: g0[B.names[ARMS[sd][2]]].copy() for sd in ("L", "R")}
        # the weight
        dw = row["weight"] * s * axis
        L[HI][0] = np.asarray(L[HI][0], float) + dw
        # the torso, the head turned back half of it
        tw = row["torso"] * s
        rotw(L, "Spine", Y, 0.5 * tw)
        rotw(L, "Spine2", Y, 0.5 * tw)
        rotw(L, "Neck", Y, -0.5 * tw)
        # the hands: they ride 40 % of the weight shift, the shield (or the free hand) and the sword
        # hand go up or down, the board tilts; the arms reach for them
        dy, tilt = row["shield"]
        hands["L"][:3, 3] += 0.4 * dw + np.array([0.0, dy * s, 0.0])
        hands["R"][:3, 3] += 0.4 * dw + np.array([0.0, row["sword"] * s, 0.0])
        if shield and shield not in FOREARM_SHIELDS:
            hands["L"][:3, :3] = gp.quat_mat(gp.q_axis(X, math.radians(tilt * s))) @ hands["L"][:3, :3]
        place_hand(L, "L", hands["L"])
        place_hand(L, "R", hands["R"])
        if shield in FOREARM_SHIELDS:
            rotw(L, "LeftForeArm_d", X, tilt * s)
        # one glance to the side through the middle of the loop
        gl = row["glance"] * s * math.sin(math.pi * j / P2) ** 2
        rotw(L, "Neck", Y, 0.5 * gl)
        rotw(L, "Head_d", Y, 0.5 * gl)
        plant_feet(L, feet)
        out.append(L)
    out[-1] = copy_loc(out[0])
    return out, info


def gaps(L, ref):
    g, r = G(L), G(ref)
    hands = max(float(np.linalg.norm(at(g, b) - at(r, b))) for b in ("LeftHand_d", "RightHand_d"))
    feet = max(float(np.linalg.norm(at(g, b) - at(r, b)))
               for b in ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase"))
    return hands, feet


def room(frames, props, acc_in):
    """The pack's check on every 3rd frame: how far past its sideways room the variant reaches (metres,
    <= 0: it fits), and its fails (a prop in the body...)."""
    out = os.path.join(TMP, f"room_{os.getpid()}.glb")      # one per process: units run side by side
    gp.write_clip(R.TEMPLATE, out, frames, B, name="room")
    gp.set_meta(out, out, "room", (len(frames) - 1) / FPS, False, move=0.0, label="room",
                extra={"props": {k: "x" for k in props}, **CUR_VARIANT})
    a = gp.check_clip(out, R.BODY_GLB, "loop", props=props, step=3, accept=acc_in)
    lm = a.get("lateral_m") or {}
    over = max(lm["left"] - lm["left_limit"], lm["right"] - lm["right_limit"]) if lm else 0.0
    return over, a["fails"]


def make(src, row, items, props, acc_in):
    s = 1.0
    for _ in range(8):
        fr, info = vary(src, row, s, items)
        h, f = gaps(fr[0], src[0])
        k = max(h / (MARGIN * HAND_LIM), f / (MARGIN * FOOT_LIM))
        if k > 1.0:
            s *= 0.97 / k
            continue
        over, fails = room(fr, props, acc_in)
        info["room_m"] = round(-over, 4)
        if (over <= -0.002 and not fails) or s < 0.3:
            break
        s *= 0.8           # too wide, or a prop into the body: all the changes smaller together
    info.update(scale=round(s, 3), hands_mm=round(1000 * h, 1), feet_mm=round(1000 * f, 1))
    return fr, info


# --------------------------------------------------------------------------- the pack's clips
def sources(unit):
    if unit == "roman":
        for name in ("guard", "guard_tired50", "guard_tired100"):
            yield "roman", name, os.path.join(HC, f"{name}.glb")
    else:
        yield unit, "guard", os.path.join(CC, unit, "guard.glb")


def write(culture, name, i, src_glb, frames, info, row):
    ex0 = gp.Clip(src_glb, B).extras
    base = ex0["base_pose"]
    items = [k for k, v in (ex0.get("props") or {}).items() if v is not None]
    vname = f"{name}_v{i}"
    vbase = f"{base}_v{i}"
    cdir = HC if culture == "roman" else os.path.join(CC, culture)
    pdir = HPREV if culture == "roman" else os.path.join(CPREV, culture)
    out = os.path.join(cdir, f"{vname}.glb")
    failed = out[:-4] + ".FAILED.glb"
    for p in (out, failed):
        if os.path.exists(p):
            os.remove(p)
    n = len(frames)
    seconds = (n - 1) / FPS
    gp.write_clip(R.TEMPLATE, out, frames, B, name=vname)
    ex = {k: v for k, v in ex0.items() if k not in ("seconds", "once", "move", "release", "label", "fps")}
    ex.update({"base_pose": vbase, "events": ex0.get("events") or {},
               "variant": {"of": base, "clip": name, "index": i,
                           "changes": {"weight_m": round(row["weight"] * info["scale"], 4),
                                       "spread": round(row["spread"] * info["scale"], 3),
                                       "shield_up_m": round(row["shield"][0] * info["scale"], 4),
                                       "shield_tilt_deg": round(row["shield"][1] * info["scale"], 2),
                                       "sword_up_m": round(row["sword"] * info["scale"], 4),
                                       "torso_deg": round(row["torso"] * info["scale"], 2),
                                       "glance_deg": round(row["glance"] * info["scale"], 2), "phase": round(row["phase"], 3), "warp": row["warp"],
                                       "swing": round(1.0 + (row["swing"] - 1.0) * info["scale"], 3), "period": row["period"]},
                           "first_frame_vs_base_mm": {"hands": info["hands_mm"], "feet": info["feet_mm"]}}})
    label = (ex0.get("label") or name) + f", variant {i}"
    gp.set_meta(out, out, vname, seconds, False, move=0.0, label=label, extra=ex)
    P = poses.from_clip(B, out, 0, name=vbase, culture=culture, role="guard",
                        state=ex0.get("state", "combat (3)"),
                        source={"from": f"{os.path.basename(out)} frame 0: {base}, variant {i} (0.57)"},
                        props=ex0.get("props"), variant_of=base,
                        notes=[f"Stance variant {i} of {base} (0.57): hands and feet within 8 / 10 cm of it, "
                               f"so the game crossfades from it into any strike that starts on {base}."])
    poses.save(P, culture)
    if culture == "roman":
        props = {"gladius": C.GLADIUS_GLB, "scutum": C.SCUTUM_GLB}
        acc_in = {"frontage": C.FRONTAGE, "clear": C.guard_clear()}
    else:
        props = {it: K.prop_glb(it) for it in items}
        acc_in = {"frontage": K.FRONTAGE, "culture": culture, "clear": K.guard_clear(culture, items)}
    acc = gp.check_clip(out, R.BODY_GLB, "loop", props=props, step=1, accept=acc_in)
    tag = vname if culture == "roman" else f"{culture}/{vname}"
    print("ACCEPT:", tag, "OK" if acc["ok"] else "FAIL", acc["fails"], info, flush=True)
    if not acc["ok"]:
        os.replace(out, failed)
    with open(os.path.join(pdir, f"{vname}_check.json"), "w", encoding="utf-8") as fh:
        json.dump({"summary": {"clip": os.path.basename(out if acc["ok"] else failed), "seconds": seconds,
                               "kind": "loop", "extras": ex, "variant_build": info, "accept": acc}},
                  fh, indent=1, default=str)
    return {"clip": tag, "ok": acc["ok"], "fails": acc["fails"], "seconds": round(seconds, 3), **info,
            "lint": acc.get("lint_proxy")}


def run(unit, n):
    rep = []
    for culture, name, glb in sources(unit):
        src, _ = R._clip_locals(glb)
        ex0 = gp.Clip(glb, B).extras
        items = [k for k, v in (ex0.get("props") or {}).items() if v is not None]
        if culture == "roman":
            props = {"gladius": C.GLADIUS_GLB, "scutum": C.SCUTUM_GLB}
            acc_in = {"frontage": C.FRONTAGE, "clear": C.guard_clear()}
        else:
            props = {it: K.prop_glb(it) for it in items}
            acc_in = {"frontage": K.FRONTAGE, "culture": culture, "clear": K.guard_clear(culture, items)}
        CUR_VARIANT.clear()
        CUR_VARIANT["variant"] = {"of": ex0["base_pose"]}
        CUR_VARIANT["culture"] = culture
        spare = list(range(n, len(TABLE)))
        for i in range(1, n + 1):
            # the variant's own row; where its sideways room scales it below 70 %, a spare row that
            # fits better (a stance already at the edge of its room, guard_tired100)
            best = None
            for r in [(i - 1) % len(TABLE)] + spare:
                fr, info = make(src, TABLE[r], items, props, acc_in)
                if best is None or info["scale"] > best[1]["scale"]:
                    best = (fr, info, r)
                if info["scale"] >= 0.7:
                    break
            fr, info, r = best
            if r in spare:
                spare.remove(r)
            info["row"] = r + 1
            row = TABLE[r]
            rep.append(write(culture, name, i, glb, fr, info, row))
    return rep


if __name__ == "__main__":
    argv = sys.argv[1:]
    units = argv[argv.index("--units") + 1].split(",") if "--units" in argv else ["roman", *CULTURES]
    n = int(argv[argv.index("--n") + 1]) if "--n" in argv else 3
    allrep = []
    for u in units:
        allrep += run(u, n)
    print("SUMMARY:", json.dumps(allrep, default=str), flush=True)
