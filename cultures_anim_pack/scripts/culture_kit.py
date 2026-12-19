"""Shared kit for the other cultures' clips (Cascadeur Lite 0.52).

The same body, skeleton and game rules as the hastatus (hastatus_anim_pack): clips in body.glb axes,
30 fps, one animation per clip, extras, props seated by props.gd (gamepack.ITEMS), soles never under
the floor, planted feet do not slide, once-clips start and end on their culture's base pose, the
neighbour clearance of the line. Each culture keeps its own poses in cascadeur_lite/poses/<culture>/
and its clips in clips_glb/<culture>/, its check files in previews/<culture>/.

What this module gives the culture scripts:
  pose(spec)            a pose from a Roman one: hips, feet (stance), trunk, head that looks at the
                        enemy, the weapon arm by two-bone IK with the weapon pointed along a direction,
                        the shield arm by IK with the board facing a direction (a fist-held board) or,
                        for the aspis, the forearm turned so the dish faces it (the board rides on the
                        forearm, props.gd socket LeftForeArm);
  write(...)            a clip written, given its extras, checked, kept or saved as *.FAILED.glb;
  idle / breath / shout / gait / strike / hit / death helpers built on the hastatus code.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
REPO = os.path.dirname(PACK)
HAST = os.path.join(REPO, "hastatus_anim_pack", "scripts")
sys.path.insert(0, HAST)
import build_hastatus_relaxed as R  # noqa: E402
import build_hastatus_draw as D  # noqa: E402
from build_hastatus_relaxed import B, G, LIM, X, Y, Z, gp, poses, copy_loc, blend, slerp, plant_feet, feet_of, rotw  # noqa: E402

FPS = R.FPS
HI = B.names["Hips"]
TEMPLATE = R.TEMPLATE
BODY_GLB = R.BODY_GLB
FRONTAGE = 0.9
HEAD = "Head_d" if "Head_d" in B.names else "Head"
PROPS_DIR = os.environ.get("CULTURES_PROPS") or os.path.join(PACK, "props")
# the stand-ins are named for what they stand in for; with CULTURES_PROPS set to the game's
# models/equipments the real files (props.gd's names) are used instead
STANDIN = {"spear": "spear.glb", "aspis": "aspis.glb", "hoplon": "aspis.glb", "falcata": "falcata.glb",
           "longsword": "tool_longsword_gaul.glb", "thureos": "shield_gaul.glb", "iber_scutum": "shield_iberian.glb",
           "knife": "tool_knife.glb", "bow": "tool_bow.glb", "sling": "tool_sling.glb",
           "pugio": "tool_knife.glb"}


def prop_glb(item):
    if os.environ.get("CULTURES_PROPS"):
        return os.path.join(PROPS_DIR, gp.ITEMS[item]["file"])
    return os.path.join(PROPS_DIR, STANDIN[item])


_XF = {}


def prop(item):
    """(xf in the socket's axes, model points) for an item."""
    if item not in _XF:
        pts = gp.model_points(prop_glb(item))
        _XF[item] = (gp.prop_xf(item, pts.min(0), pts.max(0)), pts)
    return _XF[item]


def socket_of(item):
    return gp.ITEMS[item]["socket"]


def placed(g, item):
    """The item's model-to-world 4x4 in globals g."""
    return g[B.names[socket_of(item)]] @ prop(item)[0]


def ends(g, item):
    """World (low end, high end) of a long item along its model Y: butt / pommel and point."""
    xf, pts = prop(item)
    M = placed(g, item)
    lo, hi = pts.min(0), pts.max(0)
    c = 0.5 * (lo + hi)
    a = M @ np.array([c[0], lo[1], c[2], 1.0])
    b = M @ np.array([c[0], hi[1], c[2], 1.0])
    return a[:3], b[:3]


def blade_pts(item):
    """Model points (point, guard) of a weapon's striking part for the board check."""
    xf, pts = prop(item)
    lo, hi = pts.min(0), pts.max(0)
    c = 0.5 * (lo + hi)
    h = hi[1] - lo[1]
    grip = gp.ITEMS[item]["grip"]
    if gp.ITEMS[item]["axes"] == gp.AXES["BLADE_DOWN"]:
        return (c[0], lo[1], c[2]), (c[0], lo[1] + (grip - 0.12) * h, c[2])
    return (c[0], hi[1], c[2]), (c[0], lo[1] + (grip + 0.06) * h, c[2])


# --------------------------------------------------------------------------- small helpers
def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def track(keys, k):
    """keys [(frame, value)] eased between."""
    if k <= keys[0][0]:
        return np.asarray(keys[0][1], float)
    for (k0, v0), (k1, v1) in zip(keys, keys[1:]):
        if k <= k1:
            w = smooth((k - k0) / max(1e-9, k1 - k0))
            return (1 - w) * np.asarray(v0, float) + w * np.asarray(v1, float)
    return np.asarray(keys[-1][1], float)


def turn_trunk(L, yaw=0.0, pitch=0.0, roll=0.0):
    for bn, w in (("Spine", 0.3), ("Spine1", 0.35), ("Spine2", 0.35)):
        if abs(yaw) > 1e-6:
            rotw(L, bn, Y, w * yaw)
        if abs(pitch) > 1e-6:
            rotw(L, bn, X, w * pitch)
        if abs(roll) > 1e-6:
            rotw(L, bn, Z, w * roll)


def hips_pos(L):
    return np.asarray(L[HI][0], float).copy()


def moved(T, d, yaw=0.0):
    """A foot 4x4 moved by d (world) and turned by yaw (deg, + to his left) about the vertical."""
    M = T.copy()
    if abs(yaw) > 1e-9:
        M[:3, :3] = gp.quat_mat(gp.q_axis(Y, math.radians(yaw))) @ M[:3, :3]
    M[:3, 3] = M[:3, 3] + np.asarray(d, float)
    return M


def step_foot(T0, T1, s, lift=0.07):
    return D.step(T0, T1, s, lift=lift)


def rel_target(L, rel):
    """(x, y, z) with x, z from the hips (body space) and y from the floor -> world."""
    h = G(L)[HI][:3, 3]
    return np.array([h[0] + rel[0], rel[1], h[2] + rel[2]])


# --------------------------------------------------------------------------- arms
def _frame(a, b):
    """Rotation taking the orthonormal pair (a0, a1) onto (b0, b1)."""
    def basis(u, v):
        u = gp._n(np.asarray(u, float))
        v = np.asarray(v, float) - (np.asarray(v, float) @ u) * u
        v = gp._n(v)
        return np.column_stack([u, v, np.cross(u, v)])
    return basis(*b) @ basis(*a).T


_REF_R = gp._ortho(G(D.GUARD)[B.names["RightHand"]][:3, :3])     # the guard's sword fist


def weapon_axis(item):
    """The item's point direction (model +Y) in its socket's axes."""
    return gp._n(prop(item)[0][:3, :3] @ Y)


def hand_for(item, d, roll, ref=None):
    """The fist's world rotation that points `item` along d (the reference fist turned onto d, then
    rolled about it)."""
    ref = _REF_R if ref is None else ref
    v = ref @ weapon_axis(item)
    d = gp._n(np.asarray(d, float))
    Ra = gp.quat_mat(gp._arc(v, d))
    return gp.quat_mat(gp.q_axis(d, math.radians(roll))) @ Ra @ ref


def _qdev(L1, L0, side):
    bones = [f"{side}Arm", f"{side}ForeArm", f"{side}Hand_d", f"{side}Hand"]
    s = 0.0
    for b in bones:
        a, c = gp._n(np.asarray(L1[B.names[b]][1], float)), gp._n(np.asarray(L0[B.names[b]][1], float))
        s += math.degrees(2 * math.acos(min(1.0, abs(float(a @ c))))) ** 2
    return s


def weapon_arm(L, item, wrist=None, d=None, roll0=0.0, rolls=range(-90, 91, 15), pole=None, prev=None,
               tip=None, keep_near=None, w_roll=0.02):
    """Right arm IK: `item` along d (the roll about it searched near roll0), the wrist at `wrist`
    (world) or the item's point at `tip`. keep_near: locals the arm should stay close to (frame to
    frame). Returns (locals, report)."""
    pole = G(L)[B.names["RightForeArm"]][:3, 3] if pole is None else np.asarray(pole, float)
    xf, pts = prop(item)
    hi = pts.max(0)
    lo = pts.min(0)
    c = 0.5 * (lo + hi)
    tip_m = np.array([c[0], hi[1], c[2]])
    best = None
    for r in rolls:
        roll = roll0 + r
        Rh = hand_for(item, d, roll)
        if tip is not None:            # the wrist so the point lands on tip
            v = xf[:3, :3] @ tip_m + xf[:3, 3]            # point in the fist's axes
            # RightHand_d (the IK wrist) and RightHand share their origin closely enough at the
            # fist; the solve below reports the miss
            w = np.asarray(tip, float) - Rh @ v
        else:
            w = np.asarray(wrist, float)
        L_, rep = D.arm_to(L, "R", w, Rh, pole, prev=prev)
        if prev is not None:
            rep = dict(rep)
        cost = sum(v * v for v in rep["over_deg"].values()) + 4.0 * rep["wrist_error_mm"] + w_roll * r * r
        if keep_near is not None:
            cost += 2.0 * _qdev(L_, keep_near, "Right")
        if best is None or cost < best[0]:
            best = (cost, L_, rep, roll)
    rep = dict(best[2])
    rep["roll"] = best[3]
    return best[1], rep


def shield_hand_rot(item, face, up):
    """The fist's world rotation that turns a fist-held board's face (model +Z) to `face` and its
    top (model +Y) to `up`."""
    M = prop(item)[0][:3, :3]
    return _frame((gp._n(M @ Z), gp._n(M @ Y)), (face, up))


def shield_fist(L, item, wrist, face, up, pole=None, prev=None):
    Rh = shield_hand_rot(item, face, up)
    pole = G(L)[B.names["LeftForeArm"]][:3, 3] if pole is None else np.asarray(pole, float)
    return D.arm_to(L, "L", np.asarray(wrist, float), Rh, pole, prev=prev)


def bow_hand_rot(item, up, toward):
    """The left fist's world rotation for a bow held at the grip: its length (model +Y) along `up`,
    its string side (model +X, from the grip to the string) toward `toward`."""
    M = prop(item)[0][:3, :3]
    return _frame((gp._n(M @ Y), gp._n(M @ X)), (gp._n(np.asarray(up, float)), np.asarray(toward, float)))


def bow_arm(L, item, wrist, up, toward, pole=None, prev=None):
    """Left arm IK for a bow (or any long thing gripped in the left fist): wrist and bow axes."""
    Rh = bow_hand_rot(item, up, toward)
    pole = G(L)[B.names["LeftForeArm"]][:3, 3] if pole is None else np.asarray(pole, float)
    return D.arm_to(L, "L", np.asarray(wrist, float), Rh, pole, prev=prev)


def free_arm(L, side, wrist, rot=None, pole=None):
    """An empty hand: the wrist at `wrist`, the hand turned to `rot` (world 3x3) or kept as it is."""
    fa = "LeftForeArm" if side == "L" else "RightForeArm"
    pole = G(L)[B.names[fa]][:3, 3] if pole is None else np.asarray(pole, float)
    return D.arm_to(L, side, np.asarray(wrist, float), rot, pole)


def hand_rot(fwd, up):
    """A world hand rotation from two directions: the hand's own +Y (wrist to knuckles) along fwd and
    its +Z toward up (orthogonalised)."""
    return _frame((Y, Z), (gp._n(np.asarray(fwd, float)), np.asarray(up, float)))


ASPIS_FACE = np.asarray(gp.AXES["ASPIS_ARM"][2], float)      # the dish's face in LeftForeArm's axes
ASPIS_UP = np.asarray(gp.AXES["ASPIS_ARM"][1], float)


def aspis_arm(L, wrist, face, up=None, pole=None, w_face=2.0, w_up=0.5, rolls=range(-180, 180, 6),
              twists=range(-90, 91, 6), w_pole=10.0):
    """Left arm IK for a board on the forearm: the wrist at `wrist`, and the forearm turned (upper
    arm roll and forearm twist searched) so the dish faces `face` (and its top leans to `up`). The
    wrist itself is left straight on the forearm (rest). Returns (locals, report)."""
    up_n, fa_n, wr_n, hd_n = poses.ARM["L"]
    loc0 = [list(x) for x in L]
    g0 = G(loc0)
    iu, ifa, iw, ih = (B.names[n] for n in (up_n, fa_n, wr_n, hd_n))
    for i in (iw, ih):
        loc0[i][1] = np.asarray(B.base[i][1], float)
    isock = B.names["LeftForeArm"]                      # the board's socket, a child of LeftForeArm_d
    R_sock = gp.quat_mat(np.asarray(loc0[isock][1], float))
    S = g0[iu][:3, 3].copy()
    PE = np.asarray(pole, float) if pole is not None else g0[ifa][:3, 3]
    T = np.asarray(wrist, float)
    face = gp._n(np.asarray(face, float))
    upv = gp._n(np.asarray(up, float)) if up is not None else None
    want = float(np.linalg.norm(T - S))

    def dist_for(fl, tw):
        Lx = [list(x) for x in loc0]
        Lx[ifa][1] = poses._elbow_q(LIM, fa_n, fl, tw)
        g = G(Lx)
        return float(np.linalg.norm(g[iw][:3, 3] - S)), Lx

    best = None
    for tw in twists:
        lo, hi = 0.0, LIM.J[fa_n]["lim"][0]
        if dist_for(lo, tw)[0] < want:
            fl = lo
        elif dist_for(hi, tw)[0] > want:
            fl = hi
        else:
            for _ in range(24):
                mid = 0.5 * (lo + hi)
                if dist_for(mid, tw)[0] > want:
                    lo = mid
                else:
                    hi = mid
            fl = 0.5 * (lo + hi)
        _, L1 = dist_for(fl, tw)
        g1 = G(L1)
        poses._set_global_rot(B, L1, g1, iu, poses._rot_between(g1[iw][:3, 3] - S, T - S) @ g1[iu][:3, :3])
        g1 = G(L1)
        ax = gp._n(T - S)
        for r in rolls:
            Rr = gp.quat_mat(gp.q_axis(ax, math.radians(r)))
            Ru = Rr @ g1[iu][:3, :3]
            Rf = gp._ortho(Rr @ g1[ifa][:3, :3]) @ R_sock
            E = S + Rr @ (g1[ifa][:3, 3] - S)
            f_act = Rf @ ASPIS_FACE
            a_face = math.degrees(math.acos(float(np.clip(f_act @ face, -1, 1))))
            cost = w_face * a_face * a_face + w_pole * 100.0 * float(np.sum((E - PE) ** 2))
            if upv is not None:
                u_act = Rf @ ASPIS_UP
                a_up = math.degrees(math.acos(float(np.clip(u_act @ upv, -1, 1))))
                cost += w_up * a_up * a_up
            if best is not None and cost >= best[0]:
                continue
            L2 = [list(x) for x in L1]
            poses._set_global_rot(B, L2, g1, iu, Ru)
            over = sum(LIM.excess(n, L2[B.names[n]][1]) ** 2 for n in (up_n, fa_n) if n in LIM.J)
            cost += 25.0 * over
            if best is None or cost < best[0]:
                best = (cost, L2, fl, tw, r, a_face)
    _, loc, fl, tw, r, a_face = best
    g = G(loc)
    rep = {"wrist_error_mm": round(1000 * float(np.linalg.norm(g[iw][:3, 3] - T)), 1), "elbow_flex_deg": round(fl, 1),
           "forearm_twist_deg": tw, "upper_arm_roll_deg": r, "face_error_deg": round(a_face, 1),
           "over_deg": {n: round(LIM.excess(n, loc[B.names[n]][1]), 1) for n in (up_n, fa_n) if n in LIM.J}}
    return loc, rep


def look_at(L, point, w_neck=0.4):
    """Neck and head turned (yaw, pitch) so the face looks at a world point."""
    g = G(L)
    ih = B.names[HEAD]
    Rh = gp._ortho(g[ih][:3, :3])
    fwd = Rh @ _HEAD_FWD
    want = gp._n(np.asarray(point, float) - g[ih][:3, 3])
    yaw = math.degrees(math.atan2(want[0], want[2]) - math.atan2(fwd[0], fwd[2]))
    yaw = (yaw + 180) % 360 - 180
    pit = math.degrees(math.asin(np.clip(-want[1], -1, 1)) - math.asin(np.clip(-fwd[1], -1, 1)))
    rotw(L, "Neck", Y, w_neck * yaw)
    rotw(L, HEAD, Y, (1 - w_neck) * yaw)
    rotw(L, "Neck", X, w_neck * pit)
    rotw(L, HEAD, X, (1 - w_neck) * pit)
    return yaw, pit


_HEAD_FWD = gp._ortho(B.rest_g[B.names[HEAD]][:3, :3]).T @ Z      # the face's forward in the head's axes


# --------------------------------------------------------------------------- poses
def roman(name):
    return poses.locals_of(B, poses.load("roman", name))


def pose(spec, base=None):
    """A pose from spec (see the culture scripts). Returns (locals, report)."""
    L = copy_loc(base if base is not None else roman(spec.get("base", "reen_guard_k")))
    rep = {}
    feet0 = feet_of(L)
    L[HI][0] = hips_pos(L) + np.asarray(spec.get("hips", (0, 0, 0)), float)
    if spec.get("pelvis"):
        yaw, pitch, roll = spec["pelvis"]
        if yaw:
            rotw(L, "Hips", Y, yaw)
        if pitch:
            rotw(L, "Hips", X, pitch)
        if roll:
            rotw(L, "Hips", Z, roll)
    if spec.get("unkink"):
        unkink(L, spec["unkink"])
    turn_trunk(L, *spec.get("trunk", (0.0, 0.0, 0.0)))
    for bn, ax, deg in spec.get("bones", []):
        rotw(L, bn, ax, deg)
    ft = {}
    for s in ("L", "R"):
        dx, dz, yaw = spec.get("feet", {}).get(s, (0.0, 0.0, 0.0))
        ft[s] = moved(feet0[s], (dx, 0.0, dz), yaw)
    plant_feet(L, ft)
    if spec.get("look") is not None:
        look_at(L, rel_target(L, spec["look"]))
    lt = spec.get("left")
    if lt:
        if lt["kind"] == "aspis":
            L, rep["left"] = aspis_arm(L, rel_target(L, lt["wrist"]), lt["face"], lt.get("up"),
                                       pole=None if lt.get("pole") is None else rel_target(L, lt["pole"]))
        elif lt["kind"] == "fist":
            L, rep["left"] = shield_fist(L, lt["item"], rel_target(L, lt["wrist"]), lt["face"], lt["up"],
                                         pole=None if lt.get("pole") is None else rel_target(L, lt["pole"]))
        elif lt["kind"] == "bow":
            L, rep["left"] = bow_arm(L, lt["item"], rel_target(L, lt["wrist"]), lt["up"], lt["toward"],
                                     pole=None if lt.get("pole") is None else rel_target(L, lt["pole"]))
        elif lt["kind"] == "free":
            L, rep["left"] = D.arm_to(L, "L", rel_target(L, lt["wrist"]), lt.get("rot"),
                                      rel_target(L, lt["pole"]) if lt.get("pole") is not None else G(L)[B.names["LeftForeArm"]][:3, 3])
    rt = spec.get("right")
    if rt and rt.get("kind") == "free":
        L, rep["right"] = free_arm(L, "R", rel_target(L, rt["wrist"]), rt.get("rot"),
                                   None if rt.get("pole") is None else rel_target(L, rt["pole"]))
    elif rt:
        pole = rel_target(L, rt["pole"]) if rt.get("pole") is not None else None
        if rt.get("tip") is not None:
            L, rep["right"] = weapon_arm(L, rt["item"], d=rt["dir"], roll0=rt.get("roll", 0.0), pole=pole,
                                         tip=rel_target(L, rt["tip"]), rolls=rt.get("rolls", range(-90, 91, 15)))
        else:
            L, rep["right"] = weapon_arm(L, rt["item"], wrist=rel_target(L, rt["wrist"]), d=rt["dir"],
                                         roll0=rt.get("roll", 0.0), pole=pole, rolls=rt.get("rolls", range(-90, 91, 15)))
    plant_feet(L, ft)
    return L, rep


def unkink(L, w=0.7):
    """Straighten the S of Spine1 against Spine2 (the Roman guard's, 28 deg past the Spine1 limit) by
    w, keeping the chest's world orientation."""
    g = G(L)
    i1, i2 = B.names["Spine1"], B.names["Spine2"]
    R2 = gp._ortho(g[i2][:3, :3])
    L[i1][1] = slerp(np.asarray(L[i1][1], float), np.asarray(B.base[i1][1], float), w)
    g = G(L)
    poses._set_global_rot(B, L, g, i2, R2)


def save_pose(L, culture, name, **meta):
    P = poses.new(name, culture, **meta)
    P["bones"] = poses.from_locals(B, L)
    poses.save(P, culture)
    return P


def load_pose(culture, name):
    return poses.locals_of(B, poses.load(culture, name))


# --------------------------------------------------------------------------- write and check
def out_dirs(culture):
    c = os.path.join(PACK, "clips_glb", culture)
    p = os.path.join(PACK, "previews", culture)
    os.makedirs(c, exist_ok=True)
    os.makedirs(p, exist_ok=True)
    return c, p


_CLEAR = {}


def guard_clear(culture, items):
    """How far the culture's guard reaches to either side of the file line (skin and props)."""
    if culture not in _CLEAR:
        c, _ = out_dirs(culture)
        acc = gp.check_clip(os.path.join(c, "guard.glb"), BODY_GLB, "loop", props={it: prop_glb(it) for it in items},
                            step=5, accept={"frontage": FRONTAGE, "culture": culture})
        _CLEAR[culture] = (acc["lateral_m"]["left"], acc["lateral_m"]["right"])
    return _CLEAR[culture]


def write(culture, name, frames, kind, label, items, extra=None, move=0.0, events=None, base=None,
          accept=None, board=None, release=None, clear=True):
    """Write the clip, its extras, check it: kept as <name>.glb or saved as <name>.FAILED.glb, with
    previews/<culture>/<name>_check.json. kind: loop | once | strike | death. items: the props shown.
    board: (weapon, shield) for the weapon-against-shield check."""
    cdir, pdir = out_dirs(culture)
    out = os.path.join(cdir, f"{name}.glb")
    failed = out[:-4] + ".FAILED.glb"
    for p in (out, failed):
        if os.path.exists(p):
            os.remove(p)
    n = len(frames)
    seconds = (n - 1) / FPS
    gp.write_clip(TEMPLATE, out, frames, B, name=name)
    ex = {"culture": culture, "frontage_m": FRONTAGE,
          "props": {it: socket_of(it) for it in items}}
    if base:
        ex["base_pose"] = base
    if events:
        ex["events"] = {k: {"frame": int(v), "time_s": round(v / FPS, 4)} for k, v in events.items()}
    ex.update(extra or {})
    gp.set_meta(out, out, name, seconds, kind != "loop", move=move, release=release, label=label, extra=ex)
    acc_in = {"frontage": FRONTAGE, "culture": culture}
    if clear and name != "guard":
        try:
            acc_in["clear"] = guard_clear(culture, [it for it in items if it in _GUARD_ITEMS.get(culture, items)])
        except FileNotFoundError:
            pass
    if board and all(b in items for b in board):
        acc_in["board_pair"] = board
        acc_in["blade_pts"] = {board[0]: blade_pts(board[0])}
    if name == "guard":                  # the guard sets the room the others may take (as the Romans')
        acc_in.pop("frontage")
    acc_in.update(accept or {})
    guard_glb = os.path.join(cdir, "guard.glb") if kind == "strike" else None
    acc = gp.check_clip(out, BODY_GLB, kind, props={it: prop_glb(it) for it in items}, guard_glb=guard_glb, step=1,
                        accept=acc_in)
    print("ACCEPT:", culture, name, "OK" if acc["ok"] else "FAIL", acc["fails"], flush=True)
    if not acc["ok"]:
        os.replace(out, failed)
    with open(os.path.join(pdir, f"{name}_check.json"), "w", encoding="utf-8") as fh:
        json.dump({"summary": {"clip": os.path.basename(out if acc["ok"] else failed), "seconds": seconds,
                               "kind": kind, "move": move, "extras": ex, "accept": acc}}, fh, indent=1, default=str)
    return acc


_GUARD_ITEMS = {}


def set_guard_items(culture, items):
    _GUARD_ITEMS[culture] = items


# --------------------------------------------------------------------------- loops and moves
def breath(base, n=60, bob=0.008, pitch=1.2, sway=0.006, head=2.0, arms=0.8, phase=0.0, feet=None):
    """A breathing guard or stance loop on `base`: hips sink and rise twice, the chest lifts, the
    weight drifts once from side to side, the head turns a little; the feet stay planted."""
    ft = feet or feet_of(base)
    out = []
    for k in range(n):
        u = 2 * math.pi * k / n + phase
        L = copy_loc(base)
        z = lambda f, a: math.sin(f * u + a) - math.sin(f * phase + a)     # 0 on the first frame
        L[HI][0] = hips_pos(L) + np.array([sway * z(1, 0.0), -bob * (0.5 - 0.5 * math.cos(2 * (u - phase))), 0.0])
        turn_trunk(L, 0.0, pitch * z(2, -0.6))
        rotw(L, "Neck", Y, head * z(1, 0.8))
        rotw(L, "LeftArm", X, -arms * z(2, -0.9))
        rotw(L, "RightArm", X, -arms * z(2, -1.1))
        plant_feet(L, ft)
        out.append(L)
    out.append(copy_loc(out[0]))
    return out


def ease_seq(A, Bp, n, feet=None):
    """n+1 frames blended from A to Bp (smoothstep), feet planted where given."""
    out = []
    for k in range(n + 1):
        L = blend(A, Bp, smooth(k / n))
        if feet is not None:
            plant_feet(L, feet)
        out.append(L)
    return out


# --------------------------------------------------------------------------- keyed arms
ARM_BONES = {"R": ["RightArm", "RightForeArm", "RightHand_d", "RightHand"],
             "L": ["LeftArm", "LeftForeArm_d", "LeftForeArm", "LeftHand_d", "LeftHand"]}


def arm_locals(L, side):
    return [np.asarray(L[B.names[n]][1], float).copy() for n in ARM_BONES[side]]


def set_arm(L, side, qs):
    for n, q in zip(ARM_BONES[side], qs):
        L[B.names[n]][1] = np.asarray(q, float)


def interp_arms(keys, k):
    """keys [(frame, [quats])]: the arm's locals at frame k on a smooth curve through the keys."""
    times = [float(t) for t, _ in keys]
    out = []
    for b in range(len(keys[0][1])):
        qs = []
        for _, q in keys:
            q = np.asarray(q[b], float)
            if qs and float(q @ qs[-1]) < 0:
                q = -q
            qs.append(q)
        out.append(D.hermite_quats(times, qs, float(k)))
    return out


def solve_key(L, side, spec, prev_roll=None, near=None):
    """One key of an arm on the body pose L. spec: right {"item", "wrist" (world), "dir", "roll"} or
    left aspis {"wrist", "face", "up", "pole"} or fist shield {"item", "wrist", "face", "up"}."""
    if spec.get("kind") == "free":
        return free_arm(L, side, spec["wrist"], spec.get("rot"), spec.get("pole"))
    if spec.get("kind") == "bow":
        return bow_arm(L, spec["item"], spec["wrist"], spec["up"], spec["toward"], pole=spec.get("pole"))
    if side == "R":
        r0 = spec.get("roll", 0.0) if prev_roll is None else prev_roll
        rolls = spec.get("rolls", range(-30, 31, 10) if prev_roll is not None else range(-90, 91, 15))
        L2, rep = weapon_arm(L, spec["item"], wrist=spec.get("wrist"), tip=spec.get("tip"), d=spec["dir"], roll0=r0,
                             rolls=rolls, pole=spec.get("pole"), keep_near=near)
        return L2, rep
    if spec.get("kind", "aspis") == "aspis":
        return aspis_arm(L, spec["wrist"], spec["face"], spec.get("up"), pole=spec.get("pole"))
    return shield_fist(L, spec["item"], spec["wrist"], spec["face"], spec["up"], pole=spec.get("pole"))


def _lerp_specs(ks, k, Lb):
    """The weapon arm's wrist and direction at frame k, eased between the keys (None: the base)."""
    for (k0, s0), (k1, s1) in zip(ks, ks[1:]):
        if k0 <= k <= k1:
            w = smooth((k - k0) / max(1e-9, k1 - k0))
            a, b = s0(Lb), s1(Lb)
            out = dict(b)
            out["wrist"] = (1 - w) * np.asarray(a["wrist"], float) + w * np.asarray(b["wrist"], float)
            out["dir"] = gp._n((1 - w) * np.asarray(a["dir"], float) + w * np.asarray(b["dir"], float))
            if a.get("pole") is not None and b.get("pole") is not None:
                out["pole"] = (1 - w) * np.asarray(a["pole"], float) + w * np.asarray(b["pole"], float)
            else:
                out.pop("pole", None)
            return out
    return ks[-1][1](Lb)


def smooth_arm(frames, side, passes=2):
    """A [1 2 1] filter over time on the arm's local rotations (ends kept): a solve that flips its
    forearm twist between two frames is spread over the frames around it."""
    names = ARM_BONES[side]
    m = len(frames)
    if m < 3:
        return
    for bn in names:
        i = B.names[bn]
        Q = [gp._n(np.asarray(frames[0][i][1], float))]
        for k in range(1, m):
            q = gp._n(np.asarray(frames[k][i][1], float))
            Q.append(-q if q @ Q[-1] < 0 else q)
        Q = np.array(Q)
        for _ in range(passes):
            Q2 = Q.copy()
            Q2[1:-1] = 0.25 * Q[:-2] + 0.5 * Q[1:-1] + 0.25 * Q[2:]
            Q = Q2 / np.linalg.norm(Q2, axis=1, keepdims=True)
        for k in range(1, m - 1):
            frames[k][i][1] = Q[k]


def dense_right(n, body_fn, ks, base, item, frames):
    """The weapon arm solved on every frame along the eased key path, each frame's solve kept near the
    one before (upper-arm roll, forearm twist, the weapon's roll about its axis), so nothing pops."""
    gb = G(base)
    Rb = gp._ortho(gb[B.names["RightHand"]][:3, :3])
    d0 = gp._n(Rb @ weapon_axis(item))
    w0 = gb[B.names["RightHand_d"]][:3, 3]
    base_spec = lambda L: {"item": item, "wrist": w0 + (G(L)[HI][:3, 3] - gb[HI][:3, 3]) * np.array([1, 0, 1]), "dir": d0}
    ks = [(k, base_spec if s is None else s) for k, s in ks]
    _, rep0 = weapon_arm(base, item, wrist=w0, d=d0, keep_near=base, rolls=range(-90, 91, 15))  # the base pose's own roll
    prev, roll, near = (rep0["forearm_twist_deg"], rep0["upper_arm_roll_deg"]), rep0["roll"], base
    reps = []
    for k in range(1, n):
        L = frames[k]
        sp = _lerp_specs(ks, k, L)
        L2, rep = weapon_arm(L, item, wrist=sp["wrist"], d=sp["dir"], roll0=roll, rolls=range(-10, 11, 5),
                             pole=sp.get("pole"), prev=prev, keep_near=near, w_roll=0.0)
        set_arm(frames[k], "R", arm_locals(L2, "R"))
        prev, roll, near = (rep["forearm_twist_deg"], rep["upper_arm_roll_deg"]), rep["roll"], L2
        reps.append(rep)
    smooth_arm(frames, "R", passes=2)
    if ks[-1][0] >= n and ks[-1][1] is base_spec:     # the clip ends on the base arm: ease the solve into it
        qb = arm_locals(base, "R")
        m = min(6, n - 1)
        for k in range(n - m, n):
            w = smooth((k - (n - m)) / m)
            set_arm(frames[k], "R", [slerp(q, b, w) for q, b in zip(arm_locals(frames[k], "R"), qb)])
    return reps


def keyed_frames(n, body_fn, arm_keys, base, dense=None):
    """Frames 0..n: the body from body_fn(k) (feet planted inside), each arm through its keys.
    arm_keys[side] = [(frame, spec or None)]: None keeps `base`'s arm (the ends)."""
    keys = {}
    reps = {}
    for side, ks in arm_keys.items():
        if dense and side == "R":
            continue
        out, roll, near = [], None, copy_loc(base)
        for k, spec in ks:
            if spec is None:
                out.append((k, arm_locals(base, side)))
                continue
            Lb = body_fn(k)
            sp = spec(Lb) if callable(spec) else spec
            L2, rep = solve_key(Lb, side, sp, roll, near)
            near = L2
            roll = rep.get("roll", roll)
            reps[f"{side}{k}"] = rep
            out.append((k, arm_locals(L2, side)))
        keys[side] = out
    frames = []
    for k in range(n + 1):
        L = body_fn(k)
        for side, ks in keys.items():
            set_arm(L, side, interp_arms(ks, k))
        frames.append(L)
    if dense:                                  # dense = the weapon item: the right arm on every frame
        reps["dense"] = dense_right(n, body_fn, arm_keys["R"], base, dense, frames)
    return frames, reps


def offset(L, base, wrist_side, d):
    """The base pose's wrist on `wrist_side`, carried with the body's hips from base to L, plus d."""
    bh, h = G(base)[HI][:3, 3], G(L)[HI][:3, 3]
    w = G(base)[B.names["RightHand_d" if wrist_side == "R" else "LeftHand_d"]][:3, 3]
    return w + (h - bh) * np.array([1.0, 0.0, 1.0]) + np.asarray(d, float)


# --------------------------------------------------------------------------- gait
def src_cycle(kind):
    """The hastatus' in-place walk or run (locals) and its foot phase (+1: left foot forward)."""
    src, _ = R._clip_locals(R.WALK_GLB if kind == "walk" else R.RUN_GLB)
    zs = np.array([G(L)[B.names["LeftFoot"]][2, 3] - G(L)[B.names["RightFoot"]][2, 3] for L in src])
    return src, zs / max(1e-6, np.abs(zs).max())


def gait(kind, carry, stride=1.0, lift=1.0, period=None, hips_dy=0.0, bounce=0.0, sway=0.0, lean=0.0, twist=0.0,
         swing=(0.0, 0.0), arm_fn=None, head=0.0):
    """A culture's own walk or run on the hastatus' feet: stride and foot lift scaled about the hips,
    retimed to `period` frames a cycle, the hips lower (hips_dy), sinking `bounce` at each foot strike,
    swaying `sway` m over the standing foot, the trunk leaning `lean` deg and the pelvis turning
    `twist` deg against the shoulders; the arms from the carry pose, swinging swing = (right, left)
    deg against the legs; arm_fn(L, phase, u) for anything else. Returns (frames, move m/s)."""
    src, zs = src_cycle(kind)
    sides = (("L", "LeftFoot", "LeftToeBase"), ("R", "RightFoot", "RightToeBase"))
    gs = [G(L) for L in src]
    floor = {sd: (min(g[B.names[ft]][1, 3] for g in gs), min(g[B.names[tb]][1, 3] for g in gs)) for sd, ft, tb in sides}
    P = len(src) - 1
    n = int(period or P)
    out = []
    keep = set(ARM_BONES["R"]) | set(ARM_BONES["L"]) | {"RightShoulder", "LeftShoulder", "Scabbard", "SheathedHilt"}
    for k in range(n + 1):
        u = k / n
        L0 = F.sample(src, u * P, loop=True)
        g = G(L0)
        z = float(np.interp(u * P, np.arange(P + 1), zs))
        L = copy_loc(L0)
        hz = g[HI][2, 3]
        tg = {}
        for sd, ft, tb in sides:
            T = g[B.names[ft]].copy()
            T[2, 3] = hz + (T[2, 3] - hz) * stride
            clear = max(0.0, min(T[1, 3] - floor[sd][0], g[B.names[tb]][1, 3] - floor[sd][1]))
            T[1, 3] -= (1.0 - lift) * clear
            tg[sd] = T
        L[HI][0] = hips_pos(L) + np.array([sway * math.sin(2 * math.pi * u + 0.5 * math.pi), hips_dy - bounce * z * z, 0.0])
        if twist:
            rotw(L, "Hips", Y, -twist * z)
            turn_trunk(L, twist * z * 1.2)
        if lean:
            turn_trunk(L, 0.0, lean)
        if head:
            rotw(L, "Neck", X, -head)
        for nm in keep:
            i = B.names.get(nm)
            if i is not None:
                L[i] = [np.array(x, float) for x in carry[i]]
        rotw(L, "RightArm", X, -swing[0] * z)
        rotw(L, "LeftArm", X, swing[1] * z)
        if arm_fn:
            arm_fn(L, z, u)
        plant_feet(L, tg)
        for sd, ft, tb in sides:                       # the toes as the source rolled them
            poses._set_global_rot(B, L, G(L), B.names[tb], G(L0)[B.names[tb]][:3, :3])
        out.append(L)
    out[-1] = copy_loc(out[0])
    return out, R.foot_speed(out)


import build_hastatus_fatigue as F  # noqa: E402


# --------------------------------------------------------------------------- death
def floor_exact(frames, props):
    """Lift any frame whose props, every vertex counted, still dip under the floor (the death floor
    fit samples a few hundred points of each prop, which misses a corner of a big board)."""
    import build_hastatus_deaths as DD
    PR = {}
    for it, m in props.items():
        pts = gp.model_points(m)
        PR[it] = (gp.prop_xf(it, pts.min(0), pts.max(0)), pts)
    lifts = []
    for L in frames:
        g = G(L)
        low = min(float((p @ (g[B.names[gp.ITEMS[it]["socket"]]] @ xf)[:3, :3].T
                         + (g[B.names[gp.ITEMS[it]["socket"]]] @ xf)[:3, 3])[:, 1].min()) for it, (xf, p) in PR.items())
        dy = DD.FLOOR + 0.0005 - low
        if dy > 0:
            hp = np.asarray(L[HI][0], float)
            hp[1] += dy
            L[HI][0] = list(hp)
        lifts.append(round(1000 * max(0.0, dy), 1))
    return {"lift_mm_max": max(lifts)}


def death(culture, pose_name, items, arm_keys, name="death", spec="death_c", label=None, shield=None):
    """A hastatus death (build_hastatus_deaths.SPEC[spec]) from the culture's guard: the collapse with
    the feet planted, the arms through arm_keys (frames up to the fall), the topple, every frame on the
    floor with the props, fallfix's joint limits and arm out of the body (the weapon; the shield is kept
    off the floor by the floor fit), the floor again."""
    import build_hastatus_deaths as DD
    from cascadeur_lite import fallfix
    sp = dict(DD.SPEC[spec])
    base = load_pose(culture, pose_name)
    ft = feet_of(base)

    def body(k):
        L = copy_loc(base)
        L[HI][0] = hips_pos(base) + track(sp["hip"], k)
        turn_trunk(L, float(track(sp["yaw"], k)), float(track(sp["pitch"], k)))
        for bn, ax, deg, k0, k1 in sp["bumps"]:
            b = DD.H.kick(k, k0, k1)
            if b > 1e-4:
                rotw(L, "Head_d" if bn == "Head" else bn, ax, deg * b)
        plant_feet(L, ft)
        return L
    A, _ = keyed_frames(sp["k_fall"], body, arm_keys, base)
    fr = A + DD.topple(sp, A[-1])
    fr[0] = copy_loc(base)
    props = {it: prop_glb(it) for it in items}
    rep = {"floor": DD.floor_fit(fr, sp["k_fall"], props)}
    cdir, _ = out_dirs(culture)
    tmp = os.path.join(cdir, f"_{name}_tmp.glb")
    gp.write_clip(TEMPLATE, tmp, fr, B, name=name)
    fprops = {it: p for it, p in props.items() if it != shield}
    rep["fall_fix"] = fallfix.fix_fall(tmp, B, (culture, pose_name), fprops)
    c = gp.Clip(tmp, B)
    fr2 = [B.locals_at(c, k / FPS) for k in range(c.n_frames)]
    os.remove(tmp)
    rep["floor2"] = DD.floor_fit(fr2, sp["k_fall"], props)
    rep["floor3"] = floor_exact(fr2, props)
    fr2[0] = copy_loc(base)
    return write(culture, name, fr2, "death", label or sp["label"], items,
                 base={"start": pose_name, "end": None},
                 events={"hit": DD.HIT, "fall": sp["k_fall"], "ground": sp["k_land"]},
                 extra={"hit_place": sp["place"], "state": "combat (3), death",
                        "build": {k: str(v)[:300] for k, v in rep.items()}},
                 accept={"clear": DD.DEAD_CLEAR}, clear=False)
