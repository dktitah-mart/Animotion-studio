"""Fatigue (Cascadeur Lite 0.51): one parameter f, 0 fresh ... 1 exhausted, on any clip of the game body.

    tire(frames, f, kind, contact=None, carry="combat")  ->  (frames, info)

What f does, scaled by f:
  posture    the hips sink 3.5 cm on bent knees (feet stay planted), the back rounds ~8 deg low in
             the spine, the head stays up to look at the enemy; the scutum sags (shield arm down and
             in: the hand 6 cm lower and 7 cm back at f=1, on top of the slouch), the point droops.
  breathing  loops only: the chest heaves and the shoulders lift, 1 breath per loop at f<0.75, 2 above.
             It starts and ends at zero, so the loop's first frame is the tired base pose.
  recovery   once-clips: the wind-up is up to 10 % slower, everything after the contact up to 50 %
             slower (events and extras.release move with it).
  steps      walks (in-place loops): the stride up to 30 % shorter, the swing foot lifted up to 40 %
             lower (a shuffle), the cadence up to 20 % slower; extras.move (m/s) follows.

The f=0 clips are the existing ones (guard, thrust_b, bash, march_walk). This script writes f=0.5 and
f=1 for those four: <clip>_tired50, <clip>_tired100, and the base poses reen_guard_tired50 /
reen_guard_tired100 that the tired guard, thrust and bash start and end on. The thrust is thrust_b:
the 0.45 `thrust` itself reaches 0.64 m to the right, over the 0.49 neighbour limit (0.57).

In a once-clip the sag of the arms and most of the slouch fade out through the blow (gone by frame 4,
back over the recovery): the blow itself is the clip's, only slower. Resampling puts the feet on a
straight line between their two places, and a toe that turns over in one frame (bash.glb, frame 28)
keeps the nearer frame's rotation.

    python build_hastatus_fatigue.py [--clips guard,thrust_b,bash,march_walk] [--f 0.5,1]
"""
import os
import sys
import json
import math

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_hastatus_relaxed as R  # noqa: E402
import build_hastatus_charge as C  # noqa: E402
from build_hastatus_relaxed import B, G, X, Y, Z, gp, copy_loc, rotw, plant_feet, feet_of  # noqa: E402
from cascadeur_lite import poses  # noqa: E402

CLIPS, PREV, FPS = C.CLIPS, C.PREV, C.FPS
HI = B.names["Hips"]

# the posture at f=1 (degrees about body axes, metres)
SINK = 0.035
SLOUCH = (("Spine", X, 6.0), ("Spine2", X, 2.0), ("Neck", X, -4.0), ("Head_d", X, -2.0))   # Spine1 is at its limit in the guard; 0.54: Head_d, the helmet socket stays at rest
SHIELD_SAG = (("LeftArm", X, 7.0),)      # the board ~3.5 cm lower and ~4 cm in (0.53: 12 deg put its rim in the thigh)
SWORD_SAG = (("RightHand_d", X, 9.0),)     # the point droops (0.54: the fist, not the socket)
BREATH = 2.5               # chest heave at f=1 (Spine2 about X, - lifts the chest)
SHRUG = 2.5                # shoulders lift on the in-breath (LeftShoulder +Z, RightShoulder -Z)
WINDUP, RECOVERY = 0.10, 0.50
STRIDE, LIFT, CADENCE = 0.30, 0.40, 0.20
TRUNK_MIN = 0.4           # the slouch kept through the blow of a strike


def _lerp_loc(a, b, w):
    out = []
    for i in range(len(a)):
        t = (1 - w) * np.asarray(a[i][0]) + w * np.asarray(b[i][0])
        qa, qb = np.asarray(a[i][1], float), np.asarray(b[i][1], float)
        if float(qa @ qb) < 0:
            qb = -qb
        q = (1 - w) * qa + w * qb
        q = q / np.linalg.norm(q)
        s = (1 - w) * np.asarray(a[i][2]) + w * np.asarray(b[i][2])
        out.append([t, q, s])
    return out


def sample(frames, u, loop=False):
    """The pose at source time u (frames, fractional). A loop's last frame repeats its first."""
    n = len(frames)
    if loop:
        P = n - 1
        u = u % P
    u = min(max(u, 0.0), n - 1.0)
    k = int(math.floor(u))
    if k >= n - 1:
        return copy_loc(frames[-1])
    w = u - k
    if w < 1e-6:
        return copy_loc(frames[k])
    L = _lerp_loc(frames[k], frames[k + 1], w)
    # the feet go straight between their two places: a lerp of the leg's rotations alone swings a
    # foot on an arc, into the floor when the hips move in a step
    ga, gb, g = G(frames[k]), G(frames[k + 1]), G(L)
    tg, toes = {}, {}
    for sd, ft, tb in (("L", "LeftFoot", "LeftToeBase"), ("R", "RightFoot", "RightToeBase")):
        T = np.eye(4)
        T[:3, 3] = (1 - w) * ga[B.names[ft]][:3, 3] + w * gb[B.names[ft]][:3, 3]
        T[:3, :3] = _nlerp_rot(ga[B.names[ft]][:3, :3], gb[B.names[ft]][:3, :3], w)
        tg[sd] = T
        Ra, Rb = ga[B.names[tb]][:3, :3], gb[B.names[tb]][:3, :3]
        # a toe that turns over by a lot in one frame (bash.glb has a 146 deg toe flip at frame 28)
        # is not swept through the floor: it keeps the nearer frame's rotation
        flip = _angle(Ra, Rb) > 45.0
        toes[tb] = (Ra if w < 0.5 else Rb) if flip else _nlerp_rot(Ra, Rb, w)
    plant_feet(L, tg)
    for tb, Rt in toes.items():           # the toes too, by their world rotation
        poses._set_global_rot(B, L, G(L), B.names[tb], Rt)
    return L


def _angle(Ra, Rb):
    Ra, Rb = gp._ortho(Ra), gp._ortho(Rb)
    return math.degrees(math.acos(float(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def _nlerp_rot(Ra, Rb, w):
    qa, qb = gp.mat_quat(gp._ortho(Ra)), gp.mat_quat(gp._ortho(Rb))
    if float(np.dot(qa, qb)) < 0:
        qb = -np.asarray(qb)
    q = (1 - w) * np.asarray(qa) + w * np.asarray(qb)
    return gp.quat_mat(q / np.linalg.norm(q))


def posture(L, f, carry, arms=1.0, trunk=1.0):
    """Tired posture on one frame (in place); the feet stay where they were. arms / trunk (0..1)
    fade the sag of the arms and the slouch where the clip itself drives them (the blow of a strike)."""
    feet = feet_of(L)
    L[HI][0] = np.asarray(L[HI][0], float) + np.array([0.0, -SINK * f * trunk, 0.0])
    for bn, ax, deg in SLOUCH:
        rotw(L, bn, ax, deg * f * trunk)
    for bn, ax, deg in SHIELD_SAG:
        rotw(L, bn, ax, deg * f * arms)
    if carry == "combat":
        for bn, ax, deg in SWORD_SAG:
            rotw(L, bn, ax, deg * f * arms)
    plant_feet(L, feet)


def _ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def strike_envelope(n, contact, ramp=6):
    """1 on the guard at both ends, 0 through the blow: gone by frame 4 (the first step comes under the
    board) and back over the last 2*ramp frames (the arms settle into the tired guard)."""
    a0, a1 = 0, 4                      # the board comes up at once: the front foot steps under it
    b1 = n - 1
    b0 = max(contact + 4, b1 - 2 * ramp)
    return [1.0 - _ease((k - a0) / (a1 - a0)) + _ease((k - b0) / max(1, b1 - b0)) if k > a0 else 1.0
            for k in range(n)]


def breathe(L, f, s):
    if s <= 0:
        return
    rotw(L, "Spine2", X, -BREATH * f * s)
    rotw(L, "LeftShoulder", Z, SHRUG * f * s)
    rotw(L, "RightShoulder", Z, -SHRUG * f * s)


def retime_once(frames, f, contact):
    a, b = 1.0 + WINDUP * f, 1.0 + RECOVERY * f
    n = len(frames)
    c_new = contact * a
    n_new = int(round(c_new + (n - 1 - contact) * b)) + 1
    out = []
    for j in range(n_new):
        u = j / a if j <= c_new else contact + (j - c_new) / b
        out.append(sample(frames, u))
    out[-1] = copy_loc(frames[-1])
    return out, int(round(c_new)), (a, b)


def shorten_steps(frames, f):
    """Walk (in place): stride and foot lift scaled down about the hips, the legs re-solved."""
    s, lift = 1.0 - STRIDE * f, 1.0 - LIFT * f
    sides = (("L", "LeftFoot", "LeftToeBase"), ("R", "RightFoot", "RightToeBase"))
    gs = [G(L) for L in frames]
    floor = {sd: (min(g[B.names[ft]][1, 3] for g in gs), min(g[B.names[tb]][1, 3] for g in gs)) for sd, ft, tb in sides}
    out = []
    for L0, g in zip(frames, gs):
        L = copy_loc(L0)
        hz = g[HI][2, 3]
        tg = {}
        for sd, ft, tb in sides:
            T = g[B.names[ft]].copy()
            T[2, 3] = hz + (T[2, 3] - hz) * s
            # only the clearance comes down: the height of the lower of heel and toe off the ground,
            # so a foot rolling over its toe (toe on the ground, heel up) is not pushed into the floor
            clear = max(0.0, min(T[1, 3] - floor[sd][0], g[B.names[tb]][1, 3] - floor[sd][1]))
            T[1, 3] -= (1.0 - lift) * clear
            tg[sd] = T
        # a shorter stride lets the hips ride a little lower over the feet
        plant_feet(L, tg)
        out.append(L)
    return out


def tire(frames, f, kind, contact=None, carry="combat"):
    """frames: locals per frame (the clip as built); kind: 'loop' | 'once' | 'walk'."""
    info = {"fatigue": f}
    fr = [copy_loc(L) for L in frames]
    if kind == "walk":
        fr = shorten_steps(fr, f)
        P = len(fr) - 1
        P2 = int(round(P * (1.0 + CADENCE * f)))
        fr = [sample(fr, j * P / P2, loop=True) for j in range(P2)] + [copy_loc(fr[0])]
        info.update(stride_scale=round(1.0 - STRIDE * f, 3), lift_scale=round(1.0 - LIFT * f, 3),
                    period_scale=round(P2 / P, 3))
    elif kind == "once" and contact is not None:
        fr, c2, (a, b) = retime_once(fr, f, contact)
        info.update(contact=c2, windup_scale=a, recovery_scale=b)
    if kind == "once" and contact is not None:
        env = [min(1.0, e) for e in strike_envelope(len(fr), info["contact"])]
        for L, e in zip(fr, env):
            posture(L, f, carry, arms=e, trunk=TRUNK_MIN + (1 - TRUNK_MIN) * e)
    else:
        for L in fr:
            posture(L, f, carry)
    if kind == "loop" and f > 0:
        P = len(fr) - 1
        cyc = 1 if f < 0.75 else 2
        for k, L in enumerate(fr):
            breathe(L, f, math.sin(math.pi * cyc * k / P) ** 2)
        info["breaths_per_loop"] = cyc
    return fr, info


# --------------------------------------------------------------------------- the pack's clips
def base_name(f):
    return f"reen_guard_tired{int(round(100 * f))}"


def save_base(f, glb):
    P = poses.from_clip(B, glb, 0, name=base_name(f), role="guard",
                        state=f"combat (3), fatigue {f}",
                        source={"from": f"{os.path.basename(glb)} frame 0: reen_guard_k with fatigue {f} (0.51)"},
                        props={"gladius": "RightHand", "scutum": "LeftHand"},
                        notes=["Base of the tired guard, thrust and bash (0.51): hips lower, back rounded, "
                               "scutum and sword lower."])
    poses.save(P, "roman")


def write(name, frames, kind, label, extra, move=0.0, checker="combat", save_f=None):
    out = os.path.join(CLIPS, f"{name}.glb")
    failed = out[:-4] + ".FAILED.glb"
    for p in (out, failed):
        if os.path.exists(p):
            os.remove(p)
    n = len(frames)
    seconds = (n - 1) / FPS
    gp.write_clip(R.TEMPLATE, out, frames, B, name=name)
    if checker == "combat":
        ex = {"state": "combat (3)", "props": {"gladius": "RightHand", "scutum": "LeftHand"}, "frontage_m": C.FRONTAGE}
    else:
        ex = {"state": "relaxed", "carry": "empty",
              "props": {"gladius": "sheathed", "scutum": "LeftHand", "pila": None}}   # 0.58: keys as march_walk
    ex.update(extra)
    gp.set_meta(out, out, name, seconds, kind == "once", move=move, label=label, extra=ex)
    if save_f is not None:
        save_base(save_f, out)          # the tired guard's frame 0 is the base the check compares with
    if checker == "combat":
        acc = gp.check_clip(out, C.BODY_GLB, "once" if kind == "once" else "loop",
                            props={"gladius": C.GLADIUS_GLB, "scutum": C.SCUTUM_GLB}, step=1,
                            accept={"frontage": C.FRONTAGE, "clear": C.guard_clear()})
    else:
        acc = gp.check_clip(out, R.BODY_GLB, "loop", props={"scutum": R.SCUTUM_GLB}, step=1)
    print("ACCEPT:", name, "OK" if acc["ok"] else "FAIL", acc["fails"], flush=True)
    if not acc["ok"]:
        os.replace(out, failed)
    with open(os.path.join(PREV, f"{name}_check.json"), "w", encoding="utf-8") as fh:
        json.dump({"summary": {"clip": os.path.basename(out if acc["ok"] else failed), "seconds": seconds,
                               "kind": kind, "extras": ex, "accept": acc}}, fh, indent=1, default=str)
    return acc, (out if acc["ok"] else failed)


def src_meta(name):
    c = gp.Clip(os.path.join(CLIPS, f"{name}.glb"), B)
    return c.extras


def build(name, f):
    tag = f"{name}_tired{int(round(100 * f))}"
    frames, _ = R._clip_locals(os.path.join(CLIPS, f"{name}.glb"))
    ex0 = src_meta(name)
    common = {"fatigue": f, "from": f"{name}.glb with fatigue {f} (0.51)"}
    if name == "guard":
        fr, info = tire(frames, f, "loop")
        return write(tag, fr, "loop", f"Guard, tired ({f})", {**common, **info, "base_pose": base_name(f)},
                     save_f=f)[0]
    if name in ("thrust", "bash", "thrust_b", "thrust_c"):
        rel = float(ex0.get("release"))
        contact = int(round(rel * (len(frames) - 1)))
        fr, info = tire(frames, f, "once", contact=contact)
        c2 = info.pop("contact")
        ev = {"contact": {"frame": c2, "time_s": round(c2 / FPS, 4)}}
        rel2 = round(c2 / (len(fr) - 1), 4)
        lab = (ex0.get("label") or name) + f", tired ({f})"
        return write(tag, fr, "once", lab, {**common, **info, "base_pose": base_name(f), "events": ev,
                                            "release": rel2})[0]
    if name == "march_walk":
        fr, info = tire(frames, f, "walk", carry="relaxed")
        # 0.58 (spec 053 item 3): the tired arms hang lower and closer, and the right forearm came
        # back into the thigh: the same per-frame arm clearance as the march (eased, those frames only)
        fr[-1] = copy_loc(fr[0])
        fr = R.arm_clear(fr)
        info["arm_out_deg_max"] = max(R.ARM_CLEAR_LOG[-1])
        v = float(ex0.get("move") or 0.0) * info["stride_scale"] / info["period_scale"]
        return write(tag, fr, "loop", f"March, walk, tired ({f})",
                     {**common, **info, "base_upper": "march_carry", "source_legs": ex0.get("source_legs")},
                     move=round(v, 3), checker="relaxed")[0]
    raise SystemExit(f"unknown clip {name}")


if __name__ == "__main__":
    argv = sys.argv[1:]
    want = argv[argv.index("--clips") + 1].split(",") if "--clips" in argv else ["guard", "thrust_b", "bash", "march_walk"]
    fs = [float(x) for x in argv[argv.index("--f") + 1].split(",")] if "--f" in argv else [0.5, 1.0]
    summ = {}
    for f in fs:
        for nm in want:
            a = build(nm, f)
            summ[f"{nm}_tired{int(round(100 * f))}"] = {"ok": a["ok"], "fails": a["fails"]}
    print("SUMMARY:", json.dumps(summ), flush=True)
