"""Blender side: sample the armature, run the core, write keys back.

Everything is solved in world space and written back as plain FK keys
(location on the hips, rotations on leg/arm bones), so the result
exports to glTF/FBX for Godot without constraints.
"""
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

import json

from .core import mass, contacts, flight, balance, kimodo
from .mapping import LIMBS

UP = 2  # Blender is Z-up


class Settings:
    def __init__(self, scene):
        p = scene.cascadeur_lite
        self.body_mass = p.body_mass
        self.weapon_mass = p.weapon_mass
        self.weapon_hand = p.weapon_hand
        self.shield_mass = p.shield_mass
        self.height_tol = p.height_tol
        self.speed_tol = p.speed_tol
        self.blend = p.blend_frames
        self.fade = p.fade_frames
        self.use_hands = p.use_hands
        self.lock_rotation = p.lock_rotation
        self.fix_flight = p.fix_flight
        self.fix_contacts = p.fix_contacts
        self.gravity = p.gravity
        self.frame_start = scene.frame_start
        self.frame_end = scene.frame_end
        self.use_hints = getattr(p, "use_contact_hints", True)
        self.min_air = getattr(p, "min_air_frames", 6)
        self.air_clearance = getattr(p, "air_clearance", 0.05)
        self.fix_floor = getattr(p, "fix_floor", True)
        self.floor_height = getattr(p, "floor_height", 0.0)
        self.unit = scene.unit_settings.scale_length or 1.0
        self.fps = scene.render.fps / scene.render.fps_base
        self.cm_guess = False
        self._set_scale(self.unit)

    def _set_scale(self, m_per_bu):
        self.m_per_bu = m_per_bu                   # metres per Blender unit
        self.g_bu = self.gravity / m_per_bu        # gravity in Blender units
        self.tol_scale = 1.0 / m_per_bu

    def calibrate(self, arm, m):
        """Catch a rig imported in centimetres (e.g. a Kimodo BVH loaded
        without scale 0.01): a leg several metres long means cm."""
        bones = arm.data.bones
        names = [m.get(r) for r in ("thigh_L", "shin_L")]
        if not all(n and n in bones for n in names):
            return
        leg_bu = sum(bones[n].length for n in names) * max(arm.matrix_world.to_scale())
        if leg_bu * self.unit > 5.0:
            self._set_scale(self.unit * 0.01)
            self.cm_guess = True


def _world(arm):
    return arm.matrix_world


def effector_points(arm, m, pb_get):
    """World points used for contact detection, per effector."""
    W = _world(arm)
    out = {}
    for side in ("L", "R"):
        foot = pb_get(m.get(f"foot_{side}"))
        if foot is None:
            continue
        toe = pb_get(m.get(f"toe_{side}"))
        tip = toe.tail if toe is not None else foot.tail
        out[f"foot_{side}"] = {"ankle": W @ foot.head, "toe": W @ tip}
        hand = pb_get(m.get(f"hand_{side}"))
        if hand is not None:
            out[f"hand_{side}"] = {"wrist": W @ hand.head, "tip": W @ hand.tail}
    return out


def limb_tip(arm, end):
    """Lowest world point of an end bone (foot, hand) and everything under it: toe end,
    finger tips. This is what touches the floor first."""
    W = arm.matrix_world
    best = W @ end.tail
    # a hand (several fingers) also counts its finger ends; a foot stays as before 0.13
    for c, p in _tip_points(end, "head", "tail", mid=len(end.children) >= 3):
        q = W @ p
        if q.z < best.z:
            best = q
    return best


def _tip_points(end, head, tail, mid=False):
    """Joints under an end bone. A leaf's tail is only a real point for a bone right under
    the end bone (a toe); deeper leaves (ToeEnd, finger ends) get a guessed tail on import."""
    out = []
    for c in end.children_recursive:
        out.append((c, getattr(c, head)))
        if c.children or c.parent == end:
            out.append((c, getattr(c, tail)))
        elif mid:
            # 0.13: a deeper leaf (finger end) counts to the middle of its guessed length:
            # left out, finger tips went 1-5 cm under the floor in a fall
            out.append((c, (getattr(c, head) + getattr(c, tail)) * 0.5))
    return out


def rest_pitch(arm, end):
    """Pitch (radians, negative = down) from the end joint to its lowest point in the rest
    pose. For a foot that is the pitch of a foot standing flat."""
    W = arm.matrix_world
    b = end.bone
    A = W @ b.head_local
    best = W @ b.tail_local
    for c, p in _tip_points(b, "head_local", "tail_local"):
        q = W @ p
        if q.z < best.z:
            best = q
    v = best - A
    return float(np.arctan2(v.z, (v.x * v.x + v.y * v.y) ** 0.5))


def rest_ankle_height(arm, end):
    """How high the ankle stands over the sole (the lowest foot point) in the rest pose."""
    W = arm.matrix_world
    b = end.bone
    zs = [(W @ b.tail_local).z] + [(W @ p).z for _, p in _tip_points(b, "head_local", "tail_local")]
    return float((W @ b.head_local).z - min(zs))


def set_pitch(context, arm, end_, pitch):
    """Turn a foot/hand about its end joint so its lowest point has this pitch; heading kept."""
    W = arm.matrix_world
    A = W @ end_.head
    v = limb_tip(arm, end_) - A
    L = v.length
    if L < 1e-6:
        return
    h = Vector((v.x, v.y, 0.0))
    h = h.normalized() if h.length > 1e-9 else Vector((0, 1, 0))
    vn = h * (L * float(np.cos(pitch))) + Vector((0, 0, L * float(np.sin(pitch))))
    _rotate_about(arm, end_, A, v.rotation_difference(vn))
    context.view_layer.update()


TRUNK = ("hips", "spine", "chest", "neck", "head")


def trunk_points(segs):
    """Joints that may lift the whole body off the floor: hips, spine, chest, neck, head
    and the hip and shoulder joints. Knees, elbows, feet, hands, toes and fingers are fixed
    locally (the limb bends or the foot turns), never by lifting the body."""
    out = []
    for r, arr in segs.items():
        if r in TRUNK or r.startswith(("clav", "shoulder")):
            out += [arr[:, 0], arr[:, 1]]
        elif r.startswith(("thigh", "upper_arm")):
            out.append(arr[:, 0])
    return out


def trunk_low_live(arm, m):
    W = arm.matrix_world
    pbs = arm.pose.bones
    z = []
    for r, n in m.items():
        pb = pbs.get(n) if n else None
        if pb is None:
            continue
        if r in TRUNK:
            z += [(W @ pb.head).z, (W @ pb.tail).z]
            if r == "head":
                z.append(limb_tip(arm, pb).z)
        elif r.startswith(("thigh", "upper_arm")):
            z.append((W @ pb.head).z)
    return min(z) if z else float("inf")


def _pitch(v):
    return float(np.arctan2(v.z, (v.x * v.x + v.y * v.y) ** 0.5))


FLAT_TOL = np.radians(8)


def floor_limb(context, arm, up_, lo_, end_, floor, down=0.0, eps=0.005, clear=0.02,
               ref_pitch=None, max_turn=np.radians(40), raise_flat=True):
    """Local floor fix of one limb at the current frame; the body is not moved.
    down: lower the end joint by this much first (a foot or hand that was on the floor
    before the body was lifted goes back to it). The end joint (ankle, wrist) stays
    `clear` above the floor, the knee/elbow bends away from it, and a toe or finger
    tip under the floor is fixed by turning the foot/hand about the ankle/wrist when it
    points down more than it does standing (ref_pitch), else by raising the ankle/wrist.
    The foot/hand keeps its world rotation through the IK. raise_flat=False: a foot standing
    as flat as in the rest pose but under the floor is left for the caller to lift the body
    (the whole pose sank). Returns (moved, flat_sink)."""
    W = arm.matrix_world
    moved = False
    flat_sink = 0.0

    def ik(target):
        R = (W @ end_.matrix).to_quaternion()
        knee = W @ lo_.head
        two_bone_ik(context, arm, up_, lo_, end_, target, 1.0, soft=True,
                    floor=floor + clear if knee.z < floor + clear else None)
        Mw = W @ end_.matrix
        _set_world(arm, end_, Matrix.LocRotScale(Mw.translation, R, Mw.to_scale()))
        context.view_layer.update()

    A = W @ end_.head
    K = W @ lo_.head
    T = A.copy()
    T.z -= down
    T.z = max(T.z, floor + clear)
    if (T - A).length > eps or K.z < floor - eps:
        ik(T)
        moved = True
    for _ in range(2):
        A = W @ end_.head
        tip = limb_tip(arm, end_)
        d = floor - tip.z
        if d <= eps:
            break
        v = tip - A
        L = v.length
        if L < 1e-6:
            break
        ph = _pitch(v)
        need = float(np.arcsin(np.clip((floor - A.z) / L, -1.0, 1.0)))
        turn_to = need if ref_pitch is None else min(need, max(ref_pitch, ph))
        turn_to = min(turn_to, ph + max_turn)
        if turn_to > ph + 1e-3:
            h = Vector((v.x, v.y, 0.0))
            if h.length < 1e-6:
                h = (W.to_3x3() @ end_.matrix.to_3x3()) @ Vector((0, 0, 1))
                h.z = 0.0
            h = h.normalized() if h.length > 1e-9 else Vector((0, 1, 0))
            vn = h * (L * float(np.cos(turn_to))) + Vector((0, 0, L * float(np.sin(turn_to))))
            _rotate_about(arm, end_, A, v.rotation_difference(vn))
            context.view_layer.update()
            moved = True
            continue
        # pointing as flat as it stands, or turning is not enough: raise the end joint
        if not raise_flat and ref_pitch is not None and ph >= ref_pitch - FLAT_TOL:
            flat_sink = d
            break
        T = A.copy()
        T.z += d
        ik(T)
        moved = True
    return moved, flat_sink


def floor_plan(end, low, dz, floor, eps, clear, ref_pitch=None, max_turn=np.radians(40)):
    """Per-frame limb floor fix planned on the sampled motion (so it can be smoothed over
    frames instead of popping on and off). end, low: (F, 3) end joint and lowest tip point;
    dz: (F,) vertical move the body gets on that frame. Returns (raise (F,), turn (F,)):
    how much to raise the end joint and how much to pitch the foot/hand up (radians)."""
    A = end[:, UP] + dz
    P = low - end
    hl = np.hypot(P[:, 0], P[:, 1])
    L = np.maximum(np.linalg.norm(P, axis=1), 1e-9)
    ph = np.arctan2(P[:, UP], hl)
    raise1 = np.clip(floor + clear - A, 0.0, None)
    A1 = A + raise1
    d = floor - (A1 + P[:, UP])
    need = np.arcsin(np.clip((floor - A1) / L, -1.0, 1.0))
    to = need if ref_pitch is None else np.minimum(need, np.maximum(ref_pitch, ph))
    to = np.minimum(to, ph + max_turn)
    # no 5 mm dead zone on the turn: it starts from zero as the tip reaches the floor, so the
    # foot/hand does not snap by a couple of degrees when the tip goes 5 mm under it
    turn = np.where(d > 0.0, np.clip(to - ph, 0.0, None), 0.0)
    rest = np.where(d > eps, np.clip(floor - (A1 + L * np.sin(ph + turn)), 0.0, None), 0.0)
    raise_ = raise1 + rest
    raise_[raise_ < eps] = 0.0
    return raise_, turn


def mid_twist_plan(H, K, A, T, floor):
    """(F,) signed angle (radians) to turn the knee/elbow bend plane about the hip-ankle
    line so the knee/elbow stays at or above `floor` once the end joint is at T (the same
    geometry as two_bone_ik). H, K, A: (F, 3) hip/shoulder, knee/elbow, ankle/wrist as
    animated (body shift included); T: (F, 3) end joint target. 0 where nothing is needed."""
    F = len(H)
    out = np.zeros(F)
    for i in range(F):
        l1 = np.linalg.norm(K[i] - H[i])
        l2 = np.linalg.norm(A[i] - K[i])
        dv = T[i] - H[i]
        d = np.linalg.norm(dv)
        if d < 1e-9 or l1 < 1e-9:
            continue
        d = min(max(d, abs(l1 - l2) + 1e-5), l1 + l2 - 1e-5)
        u = dv / np.linalg.norm(dv)
        a = (l1 * l1 - l2 * l2 + d * d) / (2 * d)
        h = max(l1 * l1 - a * a, 0.0) ** 0.5
        b = (K[i] - H[i]) - u * np.dot(K[i] - H[i], u)
        nb = np.linalg.norm(b)
        if nb < 1e-9 or h < 1e-6:
            continue
        b /= nb
        sd = np.cross(u, b)
        c0 = H[i][UP] + u[UP] * a
        if c0 + h * b[UP] >= floor:
            continue
        R = h * np.hypot(b[UP], sd[UP])
        phi = np.arctan2(sd[UP], b[UP])
        if R < 1e-9:
            continue
        q = (floor - c0) / R
        if q >= 1.0:
            out[i] = phi                       # as high as it goes
            continue
        w = np.arccos(q)
        cands = [((x + np.pi) % (2 * np.pi)) - np.pi for x in (phi - w, phi + w)]
        out[i] = min(cands, key=abs)
    return out


def ramp_signed(raw, r):
    """Ramp a signed per-frame correction in and out over about 2r frames (raise-only on its
    size, so every frame still gets at least what it needs). Each run of non-zero frames
    keeps one sign (the sign of its largest value); the ramp frames take the nearest run's."""
    n = len(raw)
    if n == 0 or not np.any(raw):
        return raw
    sgn = np.zeros(n)
    nz = np.flatnonzero(raw)
    runs = np.split(nz, np.flatnonzero(np.diff(nz) > 1) + 1)
    for run in runs:
        sgn[run] = np.sign(raw[run][np.argmax(np.abs(raw[run]))])
    mag = _smooth_lift(np.abs(raw), r)
    for i in range(n):
        if sgn[i] == 0 and mag[i] > 0:
            j = nz[np.argmin(np.abs(nz - i))]
            sgn[i] = sgn[j]
    return mag * sgn


def apply_floor(context, arm, up_, lo_, end_, floor, dz, turn, eps, clear, twist=0.0,
                keep_rot=False, foot=False):
    """Apply a planned limb floor fix at the current frame: move the end joint up by dz
    (negative: down), bending the knee/elbow away from the floor, then pitch the foot/hand
    up by `turn` about the end joint. 0.9: the foot/hand rides with the shin/forearm (the
    knee/elbow is a hinge and the ankle/wrist keeps its angle); in 0.8 it kept its world
    rotation and the ankle took the whole turn of the shin (47 degrees past its limit on a
    limping clip). A toe or finger tip that riding puts under the floor is turned back up.
    keep_rot: a foot/hand locked in a contact on this frame keeps the world rotation the
    lock gave it (a planted foot stays flat on the floor)."""
    W = arm.matrix_world
    A = W @ end_.head
    K = W @ lo_.head
    moved = False
    if abs(dz) > 1e-6 or K.z < floor - eps or abs(twist) > 1e-4:
        R = (W @ end_.matrix).to_quaternion()
        T = A + Vector((0.0, 0.0, dz))
        # the planned twist lifts the knee/elbow; the search in two_bone_ik is only a
        # safety net for what the plan missed (it turns in 5 degree steps, so it pops)
        two_bone_ik(context, arm, up_, lo_, end_, T, 1.0, soft=True, twist=twist,
                    floor=floor if K.z < floor + clear else None)
        if keep_rot:
            Mw = W @ end_.matrix
            _set_world(arm, end_, Matrix.LocRotScale(Mw.translation, R, Mw.to_scale()))
            context.view_layer.update()
        moved = not keep_rot
    if moved:
        A = W @ end_.head
        v = limb_tip(arm, end_) - A
        L = v.length
        need = (floor - A.z) / L if L > 1e-6 else -1.0
        if L > 1e-6 and limb_tip(arm, end_).z < floor - eps and need < 1.0:
            ph, pn = _pitch(v), float(np.arcsin(np.clip(need, -1.0, 1.0)))
            turn = max(0.0, turn - max(0.0, pn - ph))      # what the plan still adds
            h = Vector((v.x, v.y, 0.0))
            h = h.normalized() if h.length > 1e-9 else Vector((0, 1, 0))
            vn = h * (L * float(np.cos(pn))) + Vector((0, 0, L * float(np.sin(pn))))
            _rotate_about(arm, end_, A, v.rotation_difference(vn))
            context.view_layer.update()
    if turn > 0.0:
        A = W @ end_.head
        v = limb_tip(arm, end_) - A
        L = v.length
        hl = hinge_local(arm, up_, lo_) if foot else None
        if L > 1e-6 and hl is not None:
            # 0.10: a foot turns up about its ankle (the knee's hinge axis), toward the shin.
            # The old turn was in the vertical plane through the toe; at push-off the toe
            # points nearly straight down, that plane flipped and the foot clicked 35 deg.
            ax = _world3(arm, lo_) @ hl
            if ax.length > 1e-6:
                ax = ax.normalized()
                shin = (W @ lo_.head) - A
                sg = 1.0 if (Quaternion(ax, 0.01) @ v).angle(shin) < v.angle(shin) else -1.0
                _rotate_about(arm, end_, A, Quaternion(ax, sg * float(turn)))
                context.view_layer.update()
                return
        if L > 1e-6:
            h = Vector((v.x, v.y, 0.0))
            h = h.normalized() if h.length > 1e-9 else Vector((0, 1, 0))
            ph = _pitch(v) + turn
            vn = h * (L * float(np.cos(ph))) + Vector((0, 0, L * float(np.sin(ph))))
            _rotate_about(arm, end_, A, v.rotation_difference(vn))
            context.view_layer.update()


def sample(context, arm, m, s):
    """Read bone heads/tails and effector points for every frame."""
    scene = context.scene
    frames = list(range(s.frame_start, s.frame_end + 1))
    W = _world(arm)
    pbs = arm.pose.bones

    def pb_get(name):
        return pbs.get(name) if name else None

    segs = {r: np.zeros((len(frames), 2, 3)) for r in m if pbs.get(m[r])}
    eff = None
    mats = {}
    low = {}
    for i, f in enumerate(frames):
        scene.frame_set(f)
        for r in segs:
            pb = pbs[m[r]]
            segs[r][i, 0] = W @ pb.head
            segs[r][i, 1] = W @ pb.tail
        pts = effector_points(arm, m, pb_get)
        if eff is None:
            eff = {e: {k: np.zeros((len(frames), 3)) for k in d} for e, d in pts.items()}
        for e, d in pts.items():
            for k, v in d.items():
                eff[e][k][i] = v
        for e in pts:
            end = pbs[m[e]]
            mats.setdefault(e, []).append((W @ end.matrix).copy())
            low.setdefault(e, []).append(np.array(limb_tip(arm, end)))
        hd = pb_get(m.get("head"))
        if hd is not None:     # eyes, jaw, head end: the face touches the floor first
            low.setdefault("head", []).append(np.array(limb_tip(arm, hd)))
    sample.low = {e: np.array(v) for e, v in low.items()}
    return frames, segs, eff, mats


def extras(m, s):
    out = []
    if s.weapon_mass > 0:
        out.append((f"hand_{s.weapon_hand}", s.weapon_mass, 1.0))
    if s.shield_mass > 0:
        other = "L" if s.weapon_hand == "R" else "R"
        out.append((f"forearm_{other}", s.shield_mass, 0.7))
    return out


HINTS_TEXT = "cascadeur_lite_contacts.json"


HINTS_PROP = "cl_contacts"


def read_hints(arm):
    """Foot contacts stored by the Kimodo NPZ loader for this armature. They live on the
    armature object itself (survive a rename); older files keep them only in a text block
    keyed by the armature's name, then a renamed armature still finds them if the text holds
    exactly one entry whose armature is gone. Returns the dict (with "renamed_from" when it
    came from another name) or None."""
    raw = arm.get(HINTS_PROP)
    if raw:
        try:
            return json.loads(raw)
        except ValueError:
            pass
    t = bpy.data.texts.get(HINTS_TEXT)
    if t is None:
        return None
    try:
        data = json.loads(t.as_string())
    except ValueError:
        return None
    if arm.name in data:
        return data[arm.name]
    gone = [k for k in data if not (bpy.data.objects.get(k) and
                                    bpy.data.objects[k].type == "ARMATURE")]
    if len(gone) == 1:
        return dict(data[gone[0]], renamed_from=gone[0])
    return None


def write_hints(arm, first_frame, feet, source):
    entry = {"source": source, "first_frame": int(first_frame),
             **{k: kimodo.to_bits(v) for k, v in feet.items()}}
    arm[HINTS_PROP] = json.dumps(entry)
    t = bpy.data.texts.get(HINTS_TEXT) or bpy.data.texts.new(HINTS_TEXT)
    try:
        data = json.loads(t.as_string()) if t.as_string().strip() else {}
    except ValueError:
        data = {}
    data[arm.name] = entry
    t.clear()
    t.write(json.dumps(data, indent=1))


GROUND_TOL_M = 0.15


def body_ground(segs, eff, s):
    """Frames where a body part other than the feet lies on the floor.
    The floor is the lowest foot height. Returns (mask (F,), points) where
    points are the low body points (arrays (F, 3)) usable as support."""
    feet = [p[:, UP] for e in eff if e.startswith("foot") for p in eff[e].values()]
    F = len(next(iter(segs.values())))
    if not feet:
        return np.zeros(F, dtype=bool), []
    floor = min(float(np.percentile(z, 2)) for z in feet)
    tol = GROUND_TOL_M * s.tol_scale
    mask = np.zeros(F, dtype=bool)
    pts = []
    for r, arr in segs.items():
        if r.startswith(("foot", "toe")):
            continue
        for k in ((0,) if r.startswith("shin") else (0, 1)):   # shin tail is the ankle
            p = arr[:, k]
            low = p[:, UP] - floor < tol
            if low.any():
                mask |= low
                pts.append(np.where(low[:, None], p, np.nan))
    mask = contacts._clean(mask, min_len=2)
    return mask, pts


HINT_LIFT_M = 0.035   # 0.13: a Kimodo contact frame with the foot's lowest point higher is dropped


def analyze(context, arm, m, s):
    s.calibrate(arm, m)
    if HINGE_PROP not in arm.keys():
        learn_hinges(context, arm, m)
    frames, segs, eff, mats = sample(context, arm, m, s)
    low = sample.low
    com, _ = mass.centre_of_mass(segs, s.body_mass, extras(m, s))
    names = [e for e in eff if e.startswith("foot") or s.use_hands]
    cont = contacts.detect({e: eff[e] for e in names}, s.fps, UP,
                           s.height_tol * s.tol_scale, s.speed_tol * s.tol_scale)
    hint_src = None
    hint_note = None
    hints = read_hints(arm) if s.use_hints else None
    if s.use_hints and not hints:
        hint_note = ("no Kimodo foot contacts stored for this armature: contacts found from "
                     "the motion (load the NPZ with Contacts NPZ to use Kimodo's)")
    elif hints and hints.get("renamed_from"):
        hint_note = (f"Kimodo foot contacts were stored for '{hints['renamed_from']}'; "
                     f"used them for '{arm.name}'")
    pivots = {}
    hint_trim = {}
    if hints:
        # 0.13: a Kimodo contact bit is not trusted where the foot is plainly in the air
        # (v5_limp: the NPZ kept foot_L down through a fall while it lifted 13 cm; the lock
        # then pulled the leg straight, the knee 87 -> 136 deg in two frames)
        flo = {e: (np.minimum(eff[e]["toe"][:, UP], low[e][:, UP]) if e in low
                   else eff[e]["toe"][:, UP]) for e in ("foot_L", "foot_R") if e in eff}
        for e in ("foot_L", "foot_R"):
            if e in cont and e in hints:
                mask = kimodo.align(kimodo.from_bits(hints[e]), hints["first_frame"], frames)
                if HINT_LIFT_M and e in flo:
                    # against the foot's own lowest point in that contact (not one floor for
                    # the clip: a clip that sinks or rises over time kept its contacts)
                    up_ = np.zeros(len(mask), dtype=bool)
                    for a_, b_ in contacts.intervals(mask):
                        seg = flo[e][a_:b_ + 1]
                        up_[a_:b_ + 1] = (seg - float(seg.min())) > HINT_LIFT_M * s.tol_scale
                    if (mask & up_).any():
                        hint_trim[e] = [frames[i] for i in np.flatnonzero(mask & up_)]
                        mask = mask & ~up_
                cont[e] = contacts._clean(mask, min_len=2)
                hk, tk = "heel_" + e[-1], "toe_" + e[-1]
                if hk in hints and tk in hints:
                    pivots[e] = tuple(kimodo.align(kimodo.from_bits(hints[k]),
                                                   hints["first_frame"], frames) for k in (hk, tk))
        hint_src = hints.get("source")
    any_c = np.zeros(len(frames), dtype=bool)
    for c in cont.values():
        any_c |= c
    # body on the ground (fall, roll, kneel): hips, back, knees or hands near
    # the floor are support too, so those frames are not a jump to correct
    ground, body_pts = body_ground(segs, eff, s)
    feet_c = any_c.copy()
    any_c |= ground
    # a fall that lands on the body is not a jump: leave it to the animation
    falls = []
    for a, b in flight.flight_phases(any_c)[0]:
        if ground[b] and not feet_c[b] and com[a, UP] - com[b, UP] > 0.3 * s.tol_scale:
            falls.append((a, b))
            any_c[a:b + 1] = True
    # a short gap between steps is not a jump: Kimodo leaves 2-6 frames between one foot's
    # contact and the next in a walk or run, with a foot skimming the floor. Only a gap of
    # at least min_air frames in which both feet get air_clearance above the floor is a flight.
    feet_z = [p[:, UP] for e in eff if e.startswith("foot") for p in eff[e].values()]
    floor_z = min(float(np.percentile(z, 2)) for z in feet_z) if feet_z else 0.0
    if s.fix_floor:      # feet sunk into the floor somewhere: the floor is still the floor
        floor_z = max(floor_z, s.floor_height * s.tol_scale)
    gaps = []
    for a, b in flight.flight_phases(any_c)[0]:
        n_air = b - a - 1
        # how high the lowest foot point gets at the top of the gap (both feet clear)
        clear = (float(np.min([z[a + 1:b] for z in feet_z], axis=0).max()) - floor_z
                 if feet_z and b - a > 1 else 0.0)
        if n_air < s.min_air or clear < s.air_clearance * s.tol_scale:
            gaps.append((a, b, n_air, clear))
            any_c[a + 1:b] = True
    delta, reports, open_ = flight.correct(com, any_c, s.fps, s.g_bu, UP, s.blend)
    # a flight is not put on the physics arc (left as animated) when:
    # 1) Kimodo's hop is lower than physics gives for its air time. The arc would then lift
    #    the body in the air and, through the blends, push it down on the push-off and
    #    landing frames, where the feet are planted: the feet went into the floor there
    #    (0.6 checked only the air frames, so a run's strides were all put on the arc).
    # 2) on the air frames, or on the push-off/landing blend frames for a foot that is not
    #    planted there, the arc would put a foot under the floor (the legs would have to tuck).
    if feet_z and reports:
        F = len(frames)
        foot_e = [e for e in eff if e.startswith("foot")]
        flow = {e: (np.minimum(eff[e]["toe"][:, UP], low[e][:, UP]) if e in low
                    else eff[e]["toe"][:, UP]) for e in foot_e}
        eps = 0.005 * s.tol_scale
        for r in reports:
            a, b = r["takeoff"], r["landing"]
            if r.get("apex_anim") is not None and r["apex_anim"] < r["apex_phys"] - eps:
                r["skipped"] = 0.0
                r["skip_reason"] = "low_hop"
            only = np.ones(F, dtype=bool)
            only[a + 1:b] = False
            d1, _, _ = flight.correct(com, only, s.fps, s.g_bu, UP, s.blend)
            sink = 0.0
            for e in foot_e:
                span = np.zeros(F, dtype=bool)
                span[a + 1:b] = True
                blend = np.zeros(F, dtype=bool)
                blend[max(0, a - s.blend):a + 1] = True
                blend[b:min(F, b + s.blend + 1)] = True
                planted = cont.get(e, np.zeros(F, dtype=bool))
                span |= blend & ~planted
                ref = np.minimum(flow[e], floor_z)
                sink = max(sink, float(np.max(np.where(span, ref - (flow[e] + d1[:, UP]), 0.0))))
            if sink > eps and not r.get("skipped"):
                r["skipped"] = sink
                r["skip_reason"] = "sink"
            if "skip_reason" in r:
                delta -= d1
    bad = balance.check(com, cont, {e: list(eff[e].values()) for e in cont},
                        s.fps, UP, margin=0.02 * s.tol_scale,
                        still_speed=0.3 * s.tol_scale)
    bad = [(f, d) for f, d in bad if not ground[f]]   # lying on the ground is not off-balance
    slide = {}
    for e, c in cont.items():
        p = next(iter(eff[e].values()))
        worst = 0.0
        for a, b in contacts.intervals(c & ~ground):   # standing contacts only
            seg = p[a:b + 1, :2]
            worst = max(worst, float(np.linalg.norm(seg - seg.mean(axis=0), axis=1).max()))
        slide[e] = worst
    return {
        "frames": frames, "segs": segs, "eff": eff, "mats": mats, "com": com,
        "contacts": cont, "any": any_c, "delta": delta, "flights": reports,
        "open_air": open_, "balance": bad, "slide": slide,
        "m_per_bu": s.m_per_bu, "cm_guess": s.cm_guess, "hint_src": hint_src,
        "ground": ground, "falls": falls, "gaps": gaps, "hint_note": hint_note,
        "hint_trim": hint_trim,
        "floor_z": floor_z, "pivots": pivots, "low": low,
        "ref_pitch": {e: rest_pitch(arm, arm.pose.bones[m[e]]) for e in eff if e.startswith("foot")},
    }


# ---------------------------------------------------------------- writing

def _densify(context, arm, frames):
    """0.16: key every frame of the range before fix() edits it. fix() reads the pose of each
    frame after keying the frame before; with sparse keys (a pose library guard keyed on two
    frames) the new key bent the curve and the next frame's pose already held part of the
    change, so the hips shift added up frame after frame (1.1 m on a 30-frame guard)."""
    ad = arm.animation_data
    act = ad.action if ad else None
    if act is None:
        return
    try:
        fcs = list(act.fcurves)
    except AttributeError:          # Blender 5 layered actions
        fcs = [fc for l in act.layers for st in l.strips for cb in st.channelbags for fc in cb.fcurves]
    if fcs and all(len(fc.keyframe_points) >= len(frames) for fc in fcs):
        return
    names = {fc.data_path.split('"')[1] for fc in fcs if fc.data_path.startswith("pose.bones[")}
    snap = []
    for f in frames:
        context.scene.frame_set(int(f))
        snap.append({n: arm.pose.bones[n].matrix_basis.copy() for n in names if n in arm.pose.bones})
    for f, pose in zip(frames, snap):
        for n, mb in pose.items():
            pb = arm.pose.bones[n]
            pb.matrix_basis = mb
            _key_bone(pb, int(f))
    context.scene.frame_set(int(frames[0]))


def _key_bone(pb, f):
    pb.keyframe_insert("location", frame=f, group=pb.name)
    if pb.rotation_mode == "QUATERNION":
        pb.keyframe_insert("rotation_quaternion", frame=f, group=pb.name)
    elif pb.rotation_mode == "AXIS_ANGLE":
        pb.keyframe_insert("rotation_axis_angle", frame=f, group=pb.name)
    else:
        pb.keyframe_insert("rotation_euler", frame=f, group=pb.name)


def _set_world(arm, pb, Mw):
    pb.matrix = arm.matrix_world.inverted() @ Mw


def _rotate_about(arm, pb, pivot, R):
    Mw = arm.matrix_world @ pb.matrix
    T = Matrix.Translation(pivot)
    _set_world(arm, pb, T @ R.to_matrix().to_4x4() @ T.inverted() @ Mw)


def _twist_y(pb):
    """Roll of a bone's local rotation about its own axis (swing-twist, twist about bone Y).
    None where it is undefined (bone swung about 180 degrees from rest)."""
    q = pb.matrix_basis.to_quaternion()
    if q.w * q.w + q.y * q.y < 1e-4:
        return None
    return 2.0 * float(np.arctan2(q.y, q.w))


def _keep_twist(context, arm, pb, tw0, pivot, child):
    """Turn the bone about its own axis (pivot -> child head, so the child does not move)
    back to the roll it had: IK swings a bone, a rig reading rotations sees no axial twist."""
    tw1 = _twist_y(pb)
    if tw0 is None or tw1 is None:
        return
    d = (tw0 - tw1 + np.pi) % (2 * np.pi) - np.pi
    ax = child - pivot
    if abs(d) < 1e-5 or ax.length < 1e-9:
        return
    _rotate_about(arm, pb, pivot, Quaternion(ax.normalized(), float(d)))
    context.view_layer.update()

# ---------------------------------------------------------------- hinge (0.9)
# A knee or elbow is a hinge: the lower bone bends about one axis fixed in the upper bone.
# The bend plane is set by turning the thigh/upper arm about its own axis; the shin/forearm
# only bends in that plane (and may roll about its own axis); the foot/hand rides with it.
# The axis is learned from the rig's own animation (mocap bends about it within a few
# degrees), kept on the armature in "cl_hinge", else taken from a bent rest pose.
HINGE_PROP = "cl_hinge"
HINGE_STRAIGHT = float(np.sin(np.radians(10)))


def _world3(arm, pb):
    M = (arm.matrix_world @ pb.matrix).to_3x3()
    return M.normalized()


def _bend_normal_local(arm, upper, lower, end):
    """Bend normal (upper->lower x lower->end) in the upper bone's local frame, and the
    sine of the bend angle."""
    W = arm.matrix_world
    H, K, A = W @ upper.head, W @ lower.head, W @ end.head
    a, b = K - H, A - K
    n = a.cross(b)
    sn = n.length / max(a.length * b.length, 1e-9)
    if n.length < 1e-12:
        return None, 0.0
    return _world3(arm, upper).inverted() @ n.normalized(), sn


def hinge_local(arm, upper, lower):
    """The hinge axis of the knee/elbow in the upper bone's local frame (oriented as the
    bend normal), or None when the rig has not shown it."""
    try:
        d = json.loads(arm.get(HINGE_PROP, "") or "{}")
    except (TypeError, ValueError):
        d = {}
    v = d.get(lower.name)
    if v:
        return Vector(v)
    # rest pose bent a little (many game rigs are): its bend normal
    bu, bl = upper.bone, lower.bone
    kids = [c for c in bl.children]
    if not kids:
        return None
    H = bu.head_local
    K = bl.head_local
    A = kids[0].head_local
    n = (K - H).cross(A - K)
    if n.length / max((K - H).length * (A - K).length, 1e-9) < np.sin(np.radians(3)):
        return None
    return (bu.matrix_local.to_3x3().normalized().inverted() @ n.normalized())


def learn_hinges(context, arm, m, frames=None, min_bent=20.0, store=True):
    """Learn each knee/elbow hinge axis from the armature's current animation: the mean
    bend normal (in the upper bone's frame) over frames bent more than min_bent degrees.
    Kept only when the samples agree (a mocap clip bends within a few degrees of it).
    Returns {lower bone name: [x, y, z]}; with store, merges it into arm["cl_hinge"]."""
    scene = context.scene
    pbs = arm.pose.bones
    if frames is None:
        a, b = scene.frame_start, scene.frame_end
        step = max(1, (b - a) // 90)
        frames = list(range(a, b + 1, step))
    cur = scene.frame_current
    limbs = [tuple(pbs.get(m.get(r, "")) for r in roles) for roles in LIMBS.values()]
    limbs = [t for t in limbs if all(x is not None for x in t)]
    acc = {t[1].name: [] for t in limbs}
    smin = float(np.sin(np.radians(min_bent)))
    for f in frames:
        scene.frame_set(f)
        for up_, lo_, end_ in limbs:
            n, sn = _bend_normal_local(arm, up_, lo_, end_)
            if n is not None and sn > smin:
                acc[lo_.name].append(np.array(n))
    scene.frame_set(cur)
    out = {}
    for name, v in acc.items():
        if len(v) < 5:
            continue
        mv = np.mean(v, axis=0)
        if np.linalg.norm(mv) < 0.95:          # the clip does not bend about one axis
            continue
        out[name] = [round(float(x), 5) for x in mv / np.linalg.norm(mv)]
    if store and out:
        try:
            d = json.loads(arm.get(HINGE_PROP, "") or "{}")
        except (TypeError, ValueError):
            d = {}
        d.update(out)
        arm[HINGE_PROP] = json.dumps(d)
    return out


HINGE_BLEND_DEG = (5.0, 25.0)   # bend angle where the hinge direction hands over to the pose's own
HINGE_IK_PULL = 1.0             # how far a fully weighted IK pulls the bend plane onto the hinge
IK_BLEND_ROT = True


def _slerp_dir(a, b, t, axis):
    """Turn unit direction a toward b by fraction t about `axis` (both are perpendicular to it)."""
    if t <= 0.0:
        return a
    if t >= 1.0:
        return b
    ang = np.arctan2(float(axis.dot(a.cross(b))), float(a.dot(b)))
    q = Quaternion(axis.normalized(), float(ang * t))
    return q @ a


def _frame3(y, n):
    y = y.normalized()
    n = (n - y * n.dot(y)).normalized()
    return Matrix((y, n, y.cross(n))).transposed()


def _hinge_pose(context, arm, upper, lower, end, H, K, A, K_new, A_new, hl):
    """Put the limb at K_new / A_new as a hinge: the upper bone turns (with its own roll)
    so its hinge axis is the normal of the new bend plane, the lower bone swings in that
    plane and keeps its own roll, the end bone rides with it."""
    W = arm.matrix_world
    du0, du1 = K - H, K_new - H
    tw_lo = _twist_y(lower)
    if hl is None:
        n, sn = _bend_normal_local(arm, upper, lower, end)
        if n is not None and sn > np.sin(np.radians(5)):
            hl = n                       # unknown rig: keep the hinge it bends about now
    n_new = None
    if hl is not None:
        n_cur = _world3(arm, upper) @ hl
        n_cur = n_cur - du0.normalized() * n_cur.dot(du0.normalized())
        c = du1.cross(A_new - K_new)
        if c.length > 1e-6 * max(du1.length * (A_new - K_new).length, 1e-9):
            n_new = c.normalized()
        elif n_cur.length > 1e-6:
            # straight: the hinge swings with the upper bone
            n_new = du0.rotation_difference(du1) @ n_cur
        if n_cur.length < 1e-6 or du0.length < 1e-9 or du1.length < 1e-9:
            n_new = None
    if n_new is None:
        # no hinge known and the limb is straight: swing both bones, keep their roll
        tw_up = _twist_y(upper)
        _rotate_about(arm, upper, H, du0.rotation_difference(du1))
        context.view_layer.update()
        _keep_twist(context, arm, upper, tw_up, H, W @ lower.head)
    else:
        D = _frame3(du1, n_new) @ _frame3(du0, n_cur).transposed()
        _rotate_about(arm, upper, H, D.to_quaternion())
        context.view_layer.update()
    K2 = W @ lower.head
    A2 = W @ end.head
    _rotate_about(arm, lower, K2, (A2 - K2).rotation_difference(A_new - K2))
    context.view_layer.update()
    _keep_twist(context, arm, lower, tw_lo, K2, W @ end.head)


def two_bone_ik(context, arm, upper, lower, end, target, w, pole=None, fallback_pole=None,
                soft=False, floor=None, twist=0.0, reach_soft=None, floor_turn=None,
                bend_min=None):
    """Analytic two-bone IK in world space, written as FK rotations.

    Keeps the current bend plane (knee/elbow direction) and bone twist,
    unless `pole` (a world point the knee/elbow points at) is given.
    `fallback_pole` is used only when the limb is straight and has no
    bend plane of its own. w blends between the current FK result (0)
    and the target (1). soft: near full reach the leg straightens gradually (the
    target is approached, not snapped to), which removes the knee pop when a
    locked foot asks for a straight leg. floor: a world height the knee/elbow
    must stay above; the bend plane turns about the hip-ankle line until it does
    (a body lying on the floor bends its knees and elbows up, not into the floor).
    twist: turn the bend plane by this angle (radians) about the hip-ankle line first;
    fix() plans it over frames (mid_twist_plan) so the knee/elbow leaves the floor smoothly.
    reach_soft: (0.11) from this share of the full length on the limb straightens gradually
    whatever the animation had, and never quite fully: near full reach a centimetre of
    target movement bent or straightened the elbow 10-45 degrees in one frame.
    bend_min: (0.27) the least bend of the knee/elbow, degrees: from 3% of the length short of
    that reach the limb straightens gradually and stops at it (a walking arm locked straight
    for half the step and snapped bent: the elbow "click").
    floor_turn: (0.11.1) turn the bend plane at least this far (radians, signed as the floor
    turn) when the floor turn is not larger already; import_anim plans it over frames so
    the knee/elbow starts turning away from the floor a few frames before it reaches it.
    The turn actually used is written to FLOOR_TURN_LOG[lower.name] when that is a dict.
    """
    if IK_BLEND_ROT and pole is None and 1e-4 < w < 1.0 - 1e-4 \
            and hinge_local(arm, upper, lower) is not None:
        # 0.10: a partial lock (the ramp into and out of a contact) solves the full lock and
        # then turns each bone only part of the way there from its own animation. Solving
        # for a part-way target instead let the bend plane (and with it the upper arm's
        # twist) swing through angles neither end has: the hand release clicked 16-18 deg.
        b0 = (upper.matrix_basis.copy(), lower.matrix_basis.copy())
        two_bone_ik(context, arm, upper, lower, end, target, 1.0, pole, fallback_pole,
                    soft, floor, twist, reach_soft, floor_turn, bend_min)
        for pb, m0 in zip((upper, lower), b0):
            q = m0.to_quaternion().slerp(pb.matrix_basis.to_quaternion(), float(w))
            loc = m0.translation.lerp(pb.matrix_basis.translation, float(w))
            pb.matrix_basis = Matrix.LocRotScale(loc, q, m0.to_scale())
        context.view_layer.update()
        return
    W = arm.matrix_world
    H = W @ upper.head
    K = W @ lower.head
    A = W @ end.head
    T = A.lerp(target, w)
    l1 = (K - H).length
    l2 = (A - K).length
    d_vec = T - H
    d = d_vec.length
    L = l1 + l2
    if soft:
        # only where the lock asks for more reach than the animation has: a leg the
        # animation itself straightens (late swing) is left as it is
        ls = 0.97 * L
        d_anim = (A - H).length
        if d > ls and d > d_anim:
            d = max(min(d_anim, d), ls + (L - ls) * (1.0 - np.exp(-(d - ls) / (L - ls))))
    if reach_soft is not None:
        ls, le = float(reach_soft) * L, L
        if d > ls and le > ls:
            d = ls + (le - ls) * (1.0 - np.exp(-(d - ls) / (le - ls)))
    if bend_min:
        le = (l1 * l1 + l2 * l2 + 2 * l1 * l2 * float(np.cos(np.radians(float(bend_min))))) ** 0.5
        ls = le - 0.03 * L
        if d > ls:
            d = ls + (le - ls) * (1.0 - np.exp(-(d - ls) / (le - ls)))
    d = min(max(d, abs(l1 - l2) + 1e-5), L - 1e-5)
    u = d_vec.normalized()
    a = (l1 * l1 - l2 * l2 + d * d) / (2 * d)
    h = max(l1 * l1 - a * a, 0.0) ** 0.5
    hl = hinge_local(arm, upper, lower)
    hw = None
    if hl is not None:
        hw = _world3(arm, upper) @ hl
    if pole is not None:
        bend = (Vector(pole) - H) - u * (Vector(pole) - H).dot(u)
    else:
        bend = (K - H) - u * (K - H).dot(u)
        if bend.length < 1e-6:
            bend = (K - H) - (A - H).normalized() * (K - H).dot((A - H).normalized())
        if hw is not None:
            # 0.9: a limb that is (nearly) straight or bent the wrong way bends where its
            # hinge lets it, not where the last few degrees of the pose happened to point.
            # 0.10: no switch at a fixed angle (that flipped the knee 17 cm in one frame when
            # the source bent sideways): the hinge direction takes over smoothly as the limb
            # straightens and as the IK weight w grows, so lock edges and near-straight frames
            # change the bend plane a little each frame.
            n_cur = (K - H).cross(A - K)
            sin_b = n_cur.length / max((K - H).length * (A - K).length, 1e-9)
            nb = u.cross(hw)
            nb = nb - u * nb.dot(u)
            if nb.length > 1e-6:
                nb = nb.normalized()
                g = bend - u * bend.dot(u)
                if g.length < 1e-6 or n_cur.dot(hw) < 0.0:
                    bend = nb
                else:
                    g = g.normalized()
                    s0, s1 = np.sin(np.radians(HINGE_BLEND_DEG[0])), np.sin(np.radians(HINGE_BLEND_DEG[1]))
                    t = min(max((sin_b - s0) / (s1 - s0), 0.0), 1.0)
                    straight = 1.0 - t * t * (3.0 - 2.0 * t)
                    al = max(straight, min(max(float(w), 0.0), 1.0) * HINGE_IK_PULL)
                    bend = _slerp_dir(g, nb, al, u)
        if bend.length < 1e-3 * l1 and fallback_pole is not None:
            bend = (Vector(fallback_pole) - H)
    bend = bend - u * bend.dot(u)
    bend = bend.normalized() if bend.length > 1e-9 else Vector((0, 1, 0))
    if twist:
        side = u.cross(bend)
        bend = bend * float(np.cos(twist)) + side * float(np.sin(twist))
    th_used = 0.0
    if floor is not None and h > 1e-6:
        bend0 = bend
        if (H + u * a + bend * h).z < floor:
            bend, th_used = _floor_turn(H, u, a, h, bend, floor, L,
                                        prev=_bend_prev(context, lower) if _is_arm(arm, lower) else None)
        ft = 0.0 if floor_turn is None else float(floor_turn)
        if abs(ft) > abs(th_used) + 1e-4 and (th_used == 0.0 or ft * th_used > 0.0):
            tm = _floor_turn_max(h, L)
            ft = float(np.clip(ft, -tm, tm))
            side = u.cross(bend0)
            b2 = bend0 * float(np.cos(ft)) + side * float(np.sin(ft))
            if abs(ft) > abs(th_used) and (H + u * a + b2 * h).z >= floor - 1e-4:
                bend, th_used = b2, ft
    if isinstance(FLOOR_TURN_LOG, dict):
        FLOOR_TURN_LOG[lower.name] = float(th_used)
    if ARM_BEND_DEG and h > 1e-6 and _is_arm(arm, lower):
        bend = _bend_rate(context, lower, u, bend, h / max(L, 1e-9))
    if isinstance(BEND_MEM, dict):
        BEND_MEM[(lower.name, int(context.scene.frame_current))] = bend.copy()
    K_new = H + u * a + bend * h
    A_new = H + u * d
    _hinge_pose(context, arm, upper, lower, end, H, K, A, K_new, A_new, hl)


FLOOR_TURN_H = (0.05, 0.25)   # 0.11: bend-circle radius / limb length where the floor turn is
                              # not allowed at all / allowed up to a half turn


FLOOR_TIE_DEG = 10.0   # 0.11: the positive turn is kept unless the negative one is this much shorter


FLOOR_TURN_LOG = None   # 0.11.1: a dict while import_anim records the floor turn of each limb


BEND_MEM = None   # 0.12: a dict {(lower bone name, frame): world bend direction} while import_anim
                  # runs, so a floor turn can stay on the side it took the frame before


ARM_BEND_DEG = 30.0      # 0.12: the elbow turns about the shoulder-wrist line no faster than this
                         # (degrees per frame at 30 fps) while import_anim runs
ARM_BEND_FREE = (0.03, 0.08)   # bend offset / arm length: below 0.03 the side is free (a straight arm has none), full limit from 0.08
                               # (a nearly straight arm's elbow barely moves), from the second on


def _is_arm(arm, lower):
    n = lower.name.lower()
    return any(t in n for t in ("forearm", "lowerarm", "elbow", "lower_arm", "fore_arm"))


def _bend_rate(context, lower, u, bend, rel_h):
    """0.12: limit how far the bend direction turns about the shoulder-wrist line since the
    frame before. The plan's elbow pole can pass close to the shoulder when a body lies down
    (the shoulder at the floor, the pole on it), and the elbow then jumped from the floor to
    26 cm up in one frame."""
    prev = _bend_prev(context, lower)
    if prev is None:
        return bend
    pv = prev - u * prev.dot(u)
    if pv.length < 1e-9:
        return bend
    pv = pv.normalized()
    ang = float(np.arccos(np.clip(pv.dot(bend), -1.0, 1.0)))
    fps = float(getattr(context.scene.render, "fps", 30) or 30)
    lim = np.radians(ARM_BEND_DEG) * 30.0 / fps
    t = min(max((rel_h - ARM_BEND_FREE[0]) / (ARM_BEND_FREE[1] - ARM_BEND_FREE[0]), 0.0), 1.0)
    t = t * t * (3.0 - 2.0 * t)
    lim = lim + (np.pi - lim) * (1.0 - t)
    if ang <= lim:
        return bend
    return _slerp_dir(pv, bend, lim / ang, u)


def _bend_prev(context, lower):
    if not isinstance(BEND_MEM, dict):
        return None
    return BEND_MEM.get((lower.name, int(context.scene.frame_current) - 1))


def _floor_turn_max(h, L):
    t = min(max((h / max(L, 1e-9) - FLOOR_TURN_H[0]) / (FLOOR_TURN_H[1] - FLOOR_TURN_H[0]), 0.0), 1.0)
    return float(np.pi * t * t * (3.0 - 2.0 * t))


def _floor_bend(H, u, a, h, bend, floor, L):
    return _floor_turn(H, u, a, h, bend, floor, L)[0]


def _floor_turn(H, u, a, h, bend, floor, L, prev=None):
    """The bend direction turned about the hip-ankle (shoulder-wrist) line, the least that
    puts the knee/elbow at `floor`. 0.11: solved exactly instead of in 5 degree steps, and
    the turn allowed shrinks smoothly as the limb straightens: a nearly straight arm lying
    on the floor has its elbow only a few cm off the line, and turning its bend plane 60-90
    degrees in one frame to gain a centimetre twisted the whole arm (the shoulder jumped
    100 degrees, the hand 46). Where the full turn is not allowed it turns as far as
    allowed toward the highest point. When the two turns that reach the floor height are
    about as long (the knee/elbow straight under its own line), the same side is taken each
    frame (the positive one, unless the other is FLOOR_TIE_DEG shorter): picking the shorter
    of two nearly equal turns let the knee swap sides from one frame to the next.
    prev: (0.12) the bend direction this knee/elbow had the frame before; when given, the
    turn whose result is nearest it is taken. With a fixed preference a shoulder coming
    down to an arm already lying on the floor made the turn needed on the preferred side
    grow past the other one, and the elbow jumped across the shoulder-hand line (86-158
    degrees, up to 45 cm in one frame)."""
    side = u.cross(bend)
    c = H + u * a
    R = float(np.hypot(bend.z, side.z))
    if R * h < 1e-9:
        return bend, 0.0
    th_max = _floor_turn_max(h, L)
    if th_max < 1e-6:
        return bend, 0.0
    psi = float(np.arctan2(side.z, bend.z))      # turn that puts the knee/elbow highest
    cth = (floor - c.z) / (h * R)
    if cth >= 1.0:
        th = psi
    else:
        dl = float(np.arccos(max(cth, -1.0)))
        cands = [float(np.remainder(psi - dl + np.pi, 2 * np.pi) - np.pi),
                 float(np.remainder(psi + dl + np.pi, 2 * np.pi) - np.pi)]
        pos = [x for x in cands if x >= 0.0]; neg = [x for x in cands if x < 0.0]
        tp = min(pos) if pos else None; tn = max(neg) if neg else None
        if tp is None:
            th = tn
        elif tn is None:
            th = tp
        elif prev is not None and prev.length > 1e-9:
            pv = prev.normalized()
            def _gap(t):
                t = float(np.clip(t, -th_max, th_max))
                return -(bend * float(np.cos(t)) + side * float(np.sin(t))).dot(pv)
            th = tp if _gap(tp) <= _gap(tn) else tn
        else:
            th = tp if tp <= -tn + np.radians(FLOOR_TIE_DEG) else tn
    th = float(np.clip(th, -th_max, th_max))
    return bend * float(np.cos(th)) + side * float(np.sin(th)), th


def _smooth_lift(raw, r):
    """Raise-only smoothing: max filter then mean filter of the same radius, so every frame
    stays at or above its raw value and the lift ramps in and out over about r frames."""
    n = len(raw)
    if n == 0 or not raw.any():
        return raw
    mx = np.array([raw[max(0, i - r):i + r + 1].max() for i in range(n)])
    return np.array([mx[max(0, i - r):i + r + 1].mean() for i in range(n)])


def lowest_z(info):
    """Per-frame height of the lowest joint of the animation as it is."""
    low = np.full(len(info["frames"]), np.inf)
    for arr in info["segs"].values():
        low = np.minimum(low, arr[:, :, UP].min(axis=1))
    for d in info["eff"].values():
        for p in d.values():
            low = np.minimum(low, p[:, UP])
    return low


def floor_lift(info, s):
    """Per-frame upward shift (Blender units) that keeps every joint at or above the floor.
    Kimodo falls and lying poses often sink a few cm into the floor."""
    F = len(info["frames"])
    if not s.fix_floor:
        return np.zeros(F)
    floor = s.floor_height * s.tol_scale
    # Only the animation's own sinking. The flight fix lowers the body to the physics arc;
    # lifting it back would undo that fix, so a flight that dips the feet under the floor
    # is reported (flight_sink) instead: the legs need tucking or the jump is too short.
    # Only the trunk lifts the body (hips, spine, chest, head, hip and shoulder joints).
    # Feet, toes, knees, hands and fingers under the floor are fixed on the limb in fix():
    # lifting the body for them pulled the standing feet off the floor.
    pts = trunk_points(info["segs"])
    if not pts:
        return np.zeros(F)
    tz = np.min([p[:, UP] for p in pts], axis=0)
    if "head" in info.get("low", {}):
        tz = np.minimum(tz, info["low"]["head"][:, UP])
    # a planted foot standing as flat as it does in the rest pose is support too: if it is
    # under the floor the whole body sank (Kimodo does that) and the body goes up. A foot
    # pointing its toe down into the floor is turned on the limb instead.
    for e, c in info.get("contacts", {}).items():
        low, ref = info.get("low", {}).get(e), info.get("ref_pitch", {}).get(e)
        if not e.startswith("foot") or low is None or ref is None:
            continue
        v = low - info["eff"][e]["ankle"]
        flat = np.arctan2(v[:, UP], np.hypot(v[:, 0], v[:, 1])) >= ref - FLAT_TOL
        sup = c & flat & ~info.get("ground", np.zeros(F, dtype=bool))
        tz = np.where(sup, np.minimum(tz, low[:, UP]), tz)
    raw = np.clip(floor - tz, 0.0, None)
    raw[raw < 0.005 * s.tol_scale] = 0.0       # ignore sub-5 mm touches
    return _smooth_lift(raw, max(2, s.blend))


def _yaw(q):
    v = q @ Vector((0.0, 1.0, 0.0))
    return float(np.arctan2(v.y, v.x))


def _ground_release(g, fade):
    """Per-frame lock factor: 0 on the ground, 1 off it, ramping down over fade+1 frames
    after the body reaches the ground and up over as many before it gets up."""
    step = 1.0 / (max(int(fade), 1) + 1)
    d = np.where(g, 0.0, 1.0)
    for t in range(1, len(d)):
        d[t] = max(d[t], d[t - 1] - step)
    for t in range(len(d) - 2, -1, -1):
        d[t] = max(d[t], d[t + 1] - step)
    return d


ANKLE_DEV_DEG = (6.0, 12.0, 35.0, 60.0)   # 0.11: locked foot: ankle off the source by this, softly capped
ANKLE_GROW_DEG = 6.0   # 0.11.1: the cap is fully on once the lock bends the ankle this much further from rest


def _cap_ankle(context, arm, lo_, end_, rel_src, w=1.0):
    """0.11: a locked foot keeps its world rotation while the IK moves the shin, so the
    ankle takes the whole change of the shin. On a limp (v5_limp) that bent it 47-56 degrees
    where the source had 31, and when the lock let go the knee dropped 55 degrees in two
    frames. The ankle now stays within ANKLE_DEV_DEG of the angle it had in the source: up
    to the first value as the lock asks, then softly toward the second; past that the foot
    turns with the shin (the heel lifts or the toe rises, as a real foot does at the end of
    the ankle's range)."""
    W = arm.matrix_world
    q_sh = (W @ lo_.matrix).to_quaternion()
    q_ft = (W @ end_.matrix).to_quaternion()
    rel = q_sh.inverted() @ q_ft
    dev = float(rel_src.rotation_difference(rel).angle)
    dev = min(dev, 2 * np.pi - dev)
    c0, c1, c2, c3 = (np.radians(x) for x in ANKLE_DEV_DEG)
    if dev <= c0 or c1 <= c0 or dev >= c3:
        return
    allowed = c0 + (c1 - c0) * (1.0 - np.exp(-(dev - c0) / (c1 - c0)))
    if dev > c2:
        # a lock that turns the shin a long way (a knee flip, a fall) is not an ankle limit:
        # there the foot keeps its world rotation as before 0.11 (the cap would roll it
        # through the floor); the cap fades out between the third and fourth value
        t = (dev - c2) / (c3 - c2)
        allowed = allowed + (dev - allowed) * t * t * (3.0 - 2.0 * t)
    # 0.11.1: only where the lock bends the ankle further from its rest angle than the
    # source had it. A lock that turns the shin about as far from rest the other way (a
    # standing foot whose shin leans another way, the clips with mixed-up contact columns)
    # keeps the foot flat on the floor: capping it there lifted the heel 1-2 cm, and the body
    # stood off balance by 12 cm where 0.10 had 3.
    q_rest = (lo_.bone.matrix_local.to_quaternion().inverted()
              @ end_.bone.matrix_local.to_quaternion())
    def _from_rest(q):
        a = float(q_rest.rotation_difference(q).angle)
        return min(a, 2 * np.pi - a)
    grow = (_from_rest(rel) - _from_rest(rel_src)) / max(np.radians(ANKLE_GROW_DEG), 1e-6)
    if grow <= 0.0:
        return
    g = min(grow, 1.0)
    g = g * g * (3.0 - 2.0 * g)
    # the cap goes in and out with the lock weight
    rel_new = rel.slerp(rel_src.slerp(rel, float(allowed / dev)), min(max(float(w), 0.0), 1.0) * g)
    Mw = W @ end_.matrix
    _set_world(arm, end_, Matrix.LocRotScale(Mw.translation, q_sh @ rel_new, Mw.to_scale()))
    context.view_layer.update()


def _yaw_to(q_ref, q_cur):
    """Turn about world up that brings q_cur's heading to q_ref's (the twist about Z of
    q_ref q_cur^-1). 0.10: works for a foot bone that points down, where the heading of
    one bone axis is undefined and used to flip the locked foot 50 deg in one frame."""
    r = q_ref @ q_cur.inverted()
    if r.w < 0.0:
        r = -r
    a = 2.0 * float(np.arctan2(r.z, r.w))
    return (a + np.pi) % (2 * np.pi) - np.pi


def lock_targets(pts, c, fade, tol, pivot=None, fi=None):
    """Pivot lock: the foot (or hand) keeps its own roll from heel to toe, only the point it
    stands on stops sliding. pts = [end point (ankle/wrist), tip point (toe/finger)].
    pivot: (heel down, toe down) masks from Kimodo; without them the toe is the pivot
    while it is on the floor, else the ankle.
    Returns per-frame horizontal correction (F, 3) for the frames this contact drives."""
    end, tip = pts
    F = len(end)
    corr = {}
    tip_floor = np.percentile(tip[:, UP], 2)
    corr_end = {}
    for a, b in contacts.intervals(c):
        cc = np.zeros((b - a + 1, 3))
        for t in range(a + 1, b + 1):
            if pivot is not None and (pivot[0][t] or pivot[1][t]):
                on_tip = bool(pivot[1][t] and not pivot[0][t])
            else:
                on_tip = tip[t, UP] - tip_floor < tol
            p = tip if on_tip else end
            step = p[t] - p[t - 1]
            step[UP] = 0.0
            cc[t - a] = cc[t - a - 1] - step
        cc -= cc.mean(axis=0)                  # spread the fix over the whole contact
        fi_ = contacts.fade_in(fade) if fi is None else int(fi)
        for t in range(max(0, a - fi_), min(F, b + fade + 1)):
            if t < a and t in corr and corr[t][0][1] < a:
                # 0.10: a short gap between two contacts: slide from the last contact's
                # correction to this one's over the gap (it used to switch in one frame,
                # which moved the foot 19 cm between frames 27 and 28 on v5_limp)
                (pa, pb), _ = corr[t]
                prev_end = corr_end[(pa, pb)]
                k = (t - pb) / float(a - pb)
                corr[t] = ((a, b) if k >= 0.5 else (pa, pb), prev_end * (1.0 - k) + cc[0] * k)
                corr.setdefault("_gap", {})[t] = ((pa, pb), (a, b), k)
                continue
            corr[t] = ((a, b), cc[min(max(t, a), b) - a])
        corr_end[(a, b)] = cc[-1]
    return corr


def fix(context, arm, m, s, info=None):
    """Apply flight correction to the hips and lock contacts with IK."""
    if info is None:
        info = analyze(context, arm, m, s)
    scene = context.scene
    pbs = arm.pose.bones
    frames = info["frames"]
    W = arm.matrix_world
    Winv3 = W.to_3x3().inverted()
    hips = pbs[m["hips"]]

    lift = floor_lift(info, s)
    if lift.any():
        info["floor"] = {"max": float(lift.max()), "frames": int((lift > 0).sum())}
    shift = (info["delta"] if s.fix_flight else np.zeros_like(info["delta"])).copy()
    if s.fix_floor and s.fix_flight and info["flights"]:
        lz = lowest_z(info)       # only what the flight fix adds, not the animation's own sinking
        sink = np.minimum(lz, s.floor_height * s.tol_scale) - (lz + lift + shift[:, UP])
        if sink.max() > 0.005 * s.tol_scale:
            info["flight_sink"] = float(sink.max())
    shift[:, UP] += lift

    locks = {}
    if s.fix_contacts:
        for e, c in info["contacts"].items():
            limb = LIMBS["leg_" + e[-1]] if e.startswith("foot") else LIMBS["arm_" + e[-1]]
            if not all(r in m for r in limb):
                continue
            # 0.10: a hand comes onto its contact over the full fade (a foot keeps the short
            # landing ramp): the hand lock turned the wrist 15 deg in one frame on the way in
            fi = s.fade if e.startswith("hand") else None
            w = contacts.lock_weights(c, s.fade, fi)
            w[~info["any"]] = 0.0   # never pull a limb down while the body is airborne
            g = info.get("ground")
            if g is not None and np.any(g):
                # lying or rolling: feet drag with the body, do not pin them. 0.10: the lock
                # lets go over a few frames after the body reaches the ground, not in one
                # (the foot jumped 18 cm in one frame on the ragdoll clip v1_base); the
                # contact frames before it stay fully locked
                w = w * _ground_release(g, s.fade)
            pts = list(info["eff"][e].values())
            corr = lock_targets(pts, c, s.fade, s.height_tol * s.tol_scale,
                                info.get("pivots", {}).get(e), fi)
            # 0.16 (api.lock_feet): a standing foot that hangs a little above the floor is put
            # down on it (up to s.snap m); the hips come down if the leg cannot reach
            snap = float(getattr(s, "snap", 0.0)) * s.tol_scale
            low = info.get("low", {}).get(e)
            if snap > 0 and e.startswith("foot") and low is not None:
                floor = s.floor_height * s.tol_scale
                for a, b in contacts.intervals(c):
                    g = float(low[a:b + 1, UP].min()) - floor
                    # a contact that already stands still on the floor is left as it is:
                    # the IK lock only added about 1 cm of wobble to a clean guard
                    dev = min(float(np.linalg.norm(p_[a:b + 1, :2] - p_[a:b + 1, :2].mean(axis=0),
                                                   axis=1).max()) for p_ in pts)
                    if dev < 0.003 * s.tol_scale and g <= 0.003 * s.tol_scale:
                        for t, v in list(corr.items()):
                            if t != "_gap" and v[0] == (a, b):
                                del corr[t]
                        info.setdefault("kept_clean", []).append([e, int(frames[a]), int(frames[b])])
                        continue
                    if 0.003 * s.tol_scale < g <= snap:
                        dz = np.array([0.0, 0.0, -g])
                        for t, v in list(corr.items()):
                            if t != "_gap" and v[0] == (a, b):
                                corr[t] = (v[0], v[1] + dz)
                        info.setdefault("put_down", {})[e] = round(max(
                            info.get("put_down", {}).get(e, 0.0), g * s.m_per_bu), 4)
            yaw_ref = {}
            for a, b in contacts.intervals(c):
                yaw_ref[(a, b)] = info["mats"][e][(a + b) // 2].to_quaternion()
            locks[e] = (limb, w, corr, pts[0], yaw_ref)

    # 0.16 (idea from foot placement in UE's GASP): a locked foot the leg cannot reach
    # (a stance too wide or too long for the rig: the foot hung in the air under a straight
    # leg) brings the hips down just enough that the leg reaches it with a bend, ramped in
    # and out over a few frames. Off in plain Fix (s.fix_reach), on in api.lock_feet.
    drop = np.zeros(len(frames))
    if getattr(s, "fix_reach", False) and locks:
        reach = float(getattr(s, "reach", 0.965))
        for e, (limb, w, corr, end_pts, _yr) in locks.items():
            if not e.startswith("foot"):
                continue
            Hs = info["segs"][limb[0]][:, 0]
            Ks = info["segs"][limb[1]][:, 0]
            As = info["segs"][limb[2]][:, 0]
            leg = float(np.median(np.linalg.norm(Ks - Hs, axis=1) + np.linalg.norm(As - Ks, axis=1)))
            L = leg * reach
            for i in range(len(frames)):
                if w[i] <= 0 or i not in corr:
                    continue
                T = np.asarray(end_pts[i], float) + corr[i][1] + np.array([0.0, 0.0, shift[i, UP]])
                H = Hs[i] + shift[i]
                d = T - H
                if float(np.linalg.norm(d)) <= L:
                    continue
                h = float(np.hypot(d[0], d[1]))
                need = (H[UP] - T[UP]) - float(np.sqrt(max(L * L - h * h, 0.0)))
                drop[i] = max(drop[i], min(max(need, 0.0), 0.25 * leg) * float(w[i]))
        if drop.any():
            drop = _smooth_lift(drop, max(2, int(round(s.fps / 10.0))))
            on = np.nonzero(drop > 0.001 * s.tol_scale)[0]
            info["reach_drop"] = {"max_m": round(float(drop.max()) * s.m_per_bu, 4),
                                  "frames": [int(frames[on[0]]), int(frames[on[-1]])] if len(on) else []}
    info["_drop"] = drop

    # floor on the limbs: which limbs need it, and on which frames a foot or hand that was
    # on the floor must follow the body lift back down
    floors = {}
    if s.fix_floor:
        floor = s.floor_height * s.tol_scale
        eps = 0.005 * s.tol_scale
        touch_tol = s.height_tol * s.tol_scale
        ramp_r = max(2, int(round(s.fps / 15.0)))      # ramps over about 4 frames at 30 fps
        for e in info["eff"]:
            limb = LIMBS["leg_" + e[-1]] if e.startswith("foot") else LIMBS["arm_" + e[-1]]
            if not all(r in m for r in limb):
                continue
            low = info.get("low", {}).get(e)
            if low is None:
                continue
            # a limb goes down with the hips (reach drop), a locked one stays on its spot
            dz = shift[:, UP] - drop * (1.0 - (np.clip(locks[e][1], 0.0, 1.0) if e in locks else 0.0))
            mid = info["segs"][limb[1]][:, 0, UP]          # knee / elbow
            end = info["segs"][limb[2]][:, 0, UP]          # ankle / wrist
            on_floor = np.minimum(low[:, UP], end) - floor < touch_tol
            # back down to where it was, but not under the floor
            down = np.where(on_floor & (lift > 0),
                            np.clip(np.minimum(lift, low[:, UP] + lift - floor), 0.0, None), 0.0)
            under = ((low[:, UP] + dz - down < floor - eps) | (mid + dz < floor - eps)
                     | (end + dz - down < floor + 0.02 * s.tol_scale - eps))
            if (down > eps).any() or under.any():
                ref = rest_pitch(arm, pbs[m[limb[2]]]) if e.startswith("foot") else None
                # "back down" switches on with the floor contact: ramp it in over a few
                # frames, but never below the floor on any frame
                if (down > eps).any():
                    down = np.minimum(_smooth_lift(down, ramp_r),
                                      np.clip(low[:, UP] + lift - floor, 0.0, None))
                raise_, turn = floor_plan(info["segs"][limb[2]][:, 0], low, dz - down, floor,
                                          eps, 0.02 * s.tol_scale, ref)
                if turn.any():
                    # 0.10: the toe/finger turn ramps in and out over a few frames (a toe
                    # rolling through the floor at push-off turned the foot 15 deg for one
                    # frame: a 35 deg click). Not into frames where the foot/hand is locked.
                    free = 1.0 - locks[e][1] if e in locks else np.ones_like(turn)
                    turn = np.maximum(turn, _smooth_lift(turn, ramp_r) * np.clip(free, 0.0, 1.0))
                # no smoothing of the raise: it follows the motion (continuous), and
                # spreading it would lift a planted foot off the floor on the frames around.
                # The knee/elbow is lifted by turning the bend plane, planned here and
                # ramped in and out over a few frames (in 0.6 it switched on in one frame
                # and the elbow popped). That turn does not move the foot or hand.
                H = info["segs"][limb[0]][:, 0] + shift
                K = info["segs"][limb[1]][:, 0] + shift
                A = info["segs"][limb[2]][:, 0] + shift
                T = A.copy()
                T[:, UP] += raise_ - down
                tw = mid_twist_plan(H, K, A, T, floor + 0.02 * s.tol_scale)
                floors[e] = (limb, down, raise_, turn, ramp_signed(tw, ramp_r))
        info["floor_limbs"] = sorted(floors)
        # how far the knee/elbow bend plane turns (the thigh/upper arm about its own axis)
        tws = {}
        for e, fl in floors.items():
            a_ = np.degrees(np.abs(fl[4]))
            if a_.max() >= 0.5:
                on = np.nonzero(a_ >= 0.5)[0]
                tws[e] = {"max_deg": round(float(a_.max()), 1),
                          "frames": [int(frames[on[0]]), int(frames[on[-1]])],
                          "at": int(frames[int(a_.argmax())])}
        info["floor_twist_deg"] = tws

    _densify(context, arm, frames)
    for i, f in enumerate(frames):
        scene.frame_set(f)
        if np.any(shift[i]) or drop[i]:
            M = hips.matrix.copy()
            M.translation = M.translation + Winv3 @ Vector(shift[i] - np.array([0.0, 0.0, drop[i]]))
            hips.matrix = M
            context.view_layer.update()
        _key_bone(hips, f)
        for e, (limb, w, corr, end_pts, yaw_ref) in locks.items():
            up_, lo_, end_ = (pbs[m[r]] for r in limb)
            if w[i] > 0 and i in corr:
                iv, cc = corr[i]
                target = Vector(end_pts[i] + cc + shift[i] * np.array([0, 0, 1.0]))
                end_rot_before = (W @ end_.matrix).to_quaternion()
                rel_before = (W @ lo_.matrix).to_quaternion().inverted() @ end_rot_before
                two_bone_ik(context, arm, up_, lo_, end_, target, float(w[i]), soft=True)
                if s.lock_rotation:
                    # yaw only: the foot keeps its heel-toe roll, it just stops spinning
                    gap = corr.get("_gap", {}).get(i)
                    if gap is not None:
                        # between two close contacts the foot turns from one stance to the next
                        d0 = _yaw_to(yaw_ref[gap[0]], end_rot_before)
                        d1 = _yaw_to(yaw_ref[gap[1]], end_rot_before)
                        dyaw = d0 + ((d1 - d0 + np.pi) % (2 * np.pi) - np.pi) * gap[2]
                    else:
                        dyaw = _yaw_to(yaw_ref[iv], end_rot_before)
                    q = Quaternion((0.0, 0.0, 1.0), dyaw * float(w[i])) @ end_rot_before
                    Mw = W @ end_.matrix
                    _set_world(arm, end_, Matrix.LocRotScale(Mw.translation, q, Mw.to_scale()))
                    context.view_layer.update()
                if e.startswith("foot"):
                    _cap_ankle(context, arm, lo_, end_, rel_before, float(w[i]))
            for pb in (up_, lo_, end_):
                _key_bone(pb, f)
        for e, (limb, down, raise_, turn, tw) in floors.items():
            up_, lo_, end_ = (pbs[m[r]] for r in limb)
            apply_floor(context, arm, up_, lo_, end_, floor, float(raise_[i] - down[i]),
                        float(turn[i]), eps, 0.02 * s.tol_scale, float(tw[i]),
                        keep_rot=e in locks and locks[e][1][i] > 0 and i in locks[e][2],
                        foot=e.startswith("foot"))
            for pb in (up_, lo_, end_):     # every frame, so the keys stay continuous
                _key_bone(pb, f)
    scene.frame_set(frames[0])
    return info


def gravity_after(context, arm, m, s, flights):
    """Re-sample and fit g on each corrected flight (quality check)."""
    frames, segs, eff, mats = sample(context, arm, m, s)
    com, _ = mass.centre_of_mass(segs, s.body_mass, extras(m, s))
    out = []
    for r in flights:
        a, b = r["takeoff"], r["landing"]
        out.append(flight.estimate_gravity(com, a, b, s.fps, UP) / s.tol_scale)
    return out, com, eff


# ---------------------------------------------------------------- display

def draw_path(name, pts, color=(1, 0.5, 0, 1)):
    cu = bpy.data.curves.get(name) or bpy.data.curves.new(name, "CURVE")
    cu.splines.clear()
    cu.dimensions = "3D"
    cu.bevel_depth = 0.006
    sp = cu.splines.new("POLY")
    sp.points.add(len(pts) - 1)
    for p, v in zip(sp.points, pts):
        p.co = (v[0], v[1], v[2], 1)
    ob = bpy.data.objects.get(name)
    if ob is None:
        ob = bpy.data.objects.new(name, cu)
        bpy.context.scene.collection.objects.link(ob)
    ob.color = color
    ob.hide_select = True
    return ob


def put_markers(scene, info):
    for mk in [mk for mk in scene.timeline_markers if mk.name.startswith("CL ")]:
        scene.timeline_markers.remove(mk)
    fr = info["frames"]
    for e, c in info["contacts"].items():
        tag = e.replace("foot_", "F").replace("hand_", "H")
        for a, b in contacts.intervals(c):
            scene.timeline_markers.new(f"CL {tag}v", frame=fr[a])
            scene.timeline_markers.new(f"CL {tag}^", frame=fr[b])
    for r in info["flights"]:
        if r["too_hard"]:
            scene.timeline_markers.new("CL !push", frame=fr[r["takeoff"]])
    for f, d in info["balance"][:50]:
        scene.timeline_markers.new("CL !bal", frame=fr[f])


def report_text(info, g_after=None):
    fr = info["frames"]
    k_cm = 100.0 * info.get("m_per_bu", 1.0)     # Blender units -> cm
    lines = ["Cascadeur Lite report", ""]
    if info.get("cm_guess"):
        lines.append("note: rig looks like it is in centimetres (leg > 5 m); "
                     "treated 1 unit = 1 cm. Import BVH with scale 0.01 to avoid this.")
    if info.get("hint_src"):
        lines.append(f"foot contacts taken from Kimodo: {info['hint_src']}")
    for e, fr_ in (info.get("hint_trim") or {}).items():
        lines.append(f"{e}: Kimodo contact dropped on {len(fr_)} frames where the foot is "
                     f"up more than {HINT_LIFT_M * 100:.1f} cm ({fr_[0]}-{fr_[-1]})")
    if info.get("hint_note"):
        lines.append("WARNING: " + info["hint_note"])
    for e, c in info["contacts"].items():
        iv = contacts.intervals(c)
        lines.append(f"{e}: {len(iv)} contacts " +
                     ", ".join(f"{fr[a]}-{fr[b]}" for a, b in iv) +
                     f"; worst slide {info['slide'][e] * k_cm:.1f} cm")
    g = info.get("ground")
    if g is not None and g.any():
        spans = ", ".join(f"{fr[a]}-{fr[b]}" for a, b in contacts.intervals(g))
        lines.append(f"body on the ground (fall, roll, knee): {spans}; counted as support, "
                     "no flight fix there")
    for a, b in info.get("falls", []):
        lines.append(f"fall {fr[a]}->{fr[b]} lands on the body: not a jump, left as is")
    gaps = info.get("gaps") or []
    if gaps:
        shown = ", ".join(f"{fr[a]}-{fr[b]}" for a, b, _, _ in gaps[:8]) + (" ..." if len(gaps) > 8 else "")
        lines.append(f"short gaps between steps, not flights (shorter than the flight minimum or a "
                     f"foot near the floor), left as is: {len(gaps)} ({shown})")
    if info.get("floor"):
        fl = info["floor"]
        lines.append(f"floor: body lifted up to {fl['max'] * k_cm:.1f} cm on {fl['frames']} frames "
                     f"(it went under the floor)")
    if info.get("flight_sink"):
        lines.append(f"WARNING: on the physics arc the feet dip {info['flight_sink'] * k_cm:.1f} cm under "
                     f"the floor in the air: tuck the legs there or make the jump longer")
    if info.get("floor_limbs"):
        lines.append("floor: fixed on the limb, body not lifted for it (knee/elbow bends away, "
                     "foot/hand turns or rises; a planted foot stays down): "
                     + ", ".join(info["floor_limbs"]))
    for e, t in sorted((info.get("floor_twist_deg") or {}).items()):
        lines.append(f"  {e}: bend plane turned up to {t['max_deg']:.0f} deg at frame {t['at']} "
                     f"(the {'thigh' if e.startswith('foot') else 'upper arm'} about its own axis, "
                     f"frames {t['frames'][0]}-{t['frames'][1]})")
    for k, r in enumerate(info["flights"]):
        if r.get("skip_reason") == "low_hop":
            lines.append(f"flight {fr[r['takeoff']]}->{fr[r['landing']]}: NOT put on the physics arc, "
                         f"the hop is lower than physics ({r['apex_anim'] * k_cm:.0f} cm vs "
                         f"{r['apex_phys'] * k_cm:.0f} cm for {r['air_time']:.2f}s in the air): the arc "
                         f"would push the planted feet into the floor at push-off and landing; "
                         f"left as animated (a run stride; for a real jump shorten the air time "
                         f"to {r['frames_for_anim_apex']:.0f} frames)")
            continue
        if r.get("skip_reason"):
            lines.append(f"flight {fr[r['takeoff']]}->{fr[r['landing']]}: NOT put on the physics arc, "
                         f"the feet would go {r['skipped'] * k_cm:.1f} cm under the floor; "
                         f"left as animated (tuck the legs or lengthen the air time to fix it)")
            continue
        lines.append(
            f"flight {fr[r['takeoff']]}->{fr[r['landing']]}: air {r['air_time']:.2f}s, "
            f"apex anim {r['apex_anim'] * k_cm:.0f} cm vs physics {r['apex_phys'] * k_cm:.0f} cm; "
            f"for the anim apex the air time should be {r['air_time_for_anim_apex']:.2f}s "
            f"({r['frames_for_anim_apex']:.0f} frames); extra push {r['takeoff_extra_g']:.1f} g, "
            f"landing {r['landing_extra_g']:.1f} g" + ("  << TOO HARD" if r["too_hard"] else ""))
        if g_after and k < len(g_after):
            lines.append(f"   after fix: fitted g = {g_after[k]:.2f} m/s^2")
    for s_, e_ in info["open_air"]:
        lines.append(f"air at clip edge {fr[s_]}-{fr[e_]}: not corrected (no take-off or landing)")
    if info["balance"]:
        lines.append(f"off-balance still frames: {len(info['balance'])} "
                     f"(first {fr[info['balance'][0][0]]}, worst "
                     f"{max(d for _, d in info['balance']) * k_cm:.0f} cm)")
    else:
        lines.append("balance: ok on still frames")
    return "\n".join(lines)
