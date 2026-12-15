"""Find humanoid bones by name: Mixamo, Unreal/MetaHuman, Rigify DEF,
NVIDIA SOMA (Kimodo somaskel77/somaskel30), generic.

Rigs with a second, deforming copy of a chain (MetaHuman-style "LeftForeArm"
plus "LeftForeArm_d", or "DEF-" copies) get the copy that actually moves the
mesh: see resolve_doubles().

Override: put a JSON dict {"role": "BoneName"} in a Blender text block
named "cascadeur_lite_map.json"; its entries win over auto-detection.
"""
import json
import re

ROLES_CENTER = {
    "hips": ["hips", "pelvis", "hip"],
    "spine": ["spine", "spine01", "spine1", "spine001", "abdomen"],
    "chest": ["spine2", "spine03", "spine02", "spine003", "spine002", "chest",
              "upperchest", "spine3", "spine04"],
    "neck": ["neck", "neck01", "neck1", "spine004"],
    "head": ["head", "spine006"],
}
ROLES_SIDE = {
    "upper_arm": ["upperarm", "arm", "uparm", "shoulderarm"],
    "forearm": ["forearm", "lowerarm", "elbow"],
    "hand": ["hand", "wrist"],
    "thigh": ["thigh", "upleg", "upperleg"],
    "shin": ["shin", "calf", "leg", "lowerleg", "knee"],
    "foot": ["foot", "ankle"],
    "toe": ["toe", "toes", "toebase", "ball", "toe01"],
}
LIMBS = {
    "leg_L": ("thigh_L", "shin_L", "foot_L"),
    "leg_R": ("thigh_R", "shin_R", "foot_R"),
    "arm_L": ("upper_arm_L", "forearm_L", "hand_L"),
    "arm_R": ("upper_arm_R", "forearm_R", "hand_R"),
}


# NVIDIA SOMA skeleton (Kimodo BVH). Its names clash with Mixamo:
# SOMA "LeftLeg" is the thigh and "LeftArm" the upper arm, so it gets an
# explicit table instead of the generic guesser.
SOMA = {
    "hips": "Hips", "spine": "Spine1", "chest": "Chest", "neck": "Neck1",
    "head": "Head",
    "upper_arm_L": "LeftArm", "forearm_L": "LeftForeArm", "hand_L": "LeftHand",
    "upper_arm_R": "RightArm", "forearm_R": "RightForeArm", "hand_R": "RightHand",
    "thigh_L": "LeftLeg", "shin_L": "LeftShin", "foot_L": "LeftFoot", "toe_L": "LeftToeBase",
    "thigh_R": "RightLeg", "shin_R": "RightShin", "foot_R": "RightFoot", "toe_R": "RightToeBase",
}


def _strip_ns(name):
    return name.split(":")[-1]


def detect_scheme(bone_names):
    """'soma' for an NVIDIA SOMA skeleton, else 'generic'."""
    names = {_strip_ns(b) for b in bone_names}
    if {"Hips", "LeftShin", "RightShin", "LeftLeg", "RightLeg", "Chest"} <= names:
        return "soma"
    return "generic"


def soma_map(bone_names):
    by_short = {_strip_ns(b): b for b in bone_names}
    return {role: by_short[n] for role, n in SOMA.items() if n in by_short}


def _norm(name):
    n = name.lower()
    if ":" in n:
        n = n.split(":")[-1]
    n = re.sub(r"^(def|org|mch|bip0?1)[-_ .]?", "", n)
    return n


def _split_side(n):
    for suf, side in ((".l", "L"), ("_l", "L"), (".left", "L"), ("_left", "L"),
                      (".r", "R"), ("_r", "R"), (".right", "R"), ("_right", "R")):
        if n.endswith(suf):
            return n[: -len(suf)], side
    for pre, side in (("left", "L"), ("l_", "L"), ("right", "R"), ("r_", "R")):
        if n.startswith(pre):
            return n[len(pre):], side
    return n, None


def _key(s):
    return re.sub(r"[^a-z0-9]", "", s)


def auto_map(bone_names):
    """Return {role: bone_name}. Roles: hips, spine, chest, neck, head,
    upper_arm_L/R, forearm_L/R, hand_L/R, thigh_L/R, shin_L/R, foot_L/R,
    toe_L/R."""
    center, side = {}, {}
    for b in bone_names:
        base, s = _split_side(_norm(b))
        k = _key(base)
        if s is None:
            center.setdefault(k, b)
        else:
            side.setdefault((k, s), b)
    out = {}
    for role, cands in ROLES_CENTER.items():
        for c in cands:
            if c in center and center[c] not in out.values():
                out[role] = center[c]
                break
    for role, cands in ROLES_SIDE.items():
        for s in ("L", "R"):
            for c in cands:
                if (c, s) in side:
                    out[f"{role}_{s}"] = side[(c, s)]
                    break
    # spine and chest must differ
    if out.get("spine") and out.get("spine") == out.get("chest"):
        out.pop("chest")
    return out


DOUBLE_SUFFIXES = ("_d", "_def", "_deform", ".d", "_drv", "_skin")
DOUBLE_PREFIXES = ("DEF-", "DEF_", "def_")


def _doubles(name, names):
    """Other bones that are copies of this one: Name_d, Name_def, DEF-Name, ..."""
    base = name
    for suf in DOUBLE_SUFFIXES:
        if base.lower().endswith(suf):
            base = base[: -len(suf)]
            break
    for pre in DOUBLE_PREFIXES:
        if base.startswith(pre):
            base = base[len(pre):]
            break
    cands = {base} | {base + s for s in DOUBLE_SUFFIXES} | {p + base for p in DOUBLE_PREFIXES}
    lower = {n.lower(): n for n in names}
    out = []
    for c in cands:
        n = c if c in names else lower.get(c.lower())
        if n and n not in out:
            out.append(n)
    return out


def _weighted(armature_obj):
    """Names of bones that carry vertex weights in the meshes skinned to this armature."""
    out = set()
    try:
        import bpy
    except ImportError:
        return out
    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        if not any(md.type == "ARMATURE" and md.object == armature_obj for md in ob.modifiers):
            continue
        idx = {vg.index: vg.name for vg in ob.vertex_groups}
        seen = set()
        for v in ob.data.vertices:
            for g in v.groups:
                if g.weight > 1e-3:
                    seen.add(g.group)
            if len(seen) == len(idx):
                break
        out |= {idx[i] for i in seen if i in idx}
    return out


def _weight_counts(armature_obj):
    """Vertex count per bone name over the meshes skinned to this armature."""
    out = {}
    try:
        import bpy
    except ImportError:
        return out
    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        if not any(md.type == "ARMATURE" and md.object == armature_obj for md in ob.modifiers):
            continue
        idx = {vg.index: vg.name for vg in ob.vertex_groups}
        for v in ob.data.vertices:
            for g in v.groups:
                if g.weight > 1e-3 and g.group in idx:
                    n = idx[g.group]
                    out[n] = out.get(n, 0) + 1
    return out


def resolve_doubles(armature_obj, m):
    """Where a mapped limb bone has a copy (LeftForeArm / LeftForeArm_d), pick, per limb,
    the copies that form a parent chain and move the mesh. Spine, neck and head take
    the copy that carries most of the skin. Returns the changed roles."""
    bones = armature_obj.data.bones
    names = [b.name for b in bones]
    weighted = None
    counts = None
    changed = {}
    for limb, roles in LIMBS.items():
        opts = []
        for r in roles:
            cur = m.get(r)
            opts.append(_doubles(cur, names) if cur else [])
        if not all(opts) or all(len(o) == 1 for o in opts):
            continue
        if weighted is None:
            weighted = _weighted(armature_obj)

        def score(chain):
            s = 0.0
            for a, b in zip(chain, chain[1:]):     # each bone a descendant of the one before
                if bones[a] not in bones[b].parent_recursive:
                    return -1.0
                s += 1.0 if bones[b].parent == bones[a] else 0.5
            for n in chain:
                s += 2.0 * (n in weighted) + 0.5 * bones[n].use_deform
            return s

        best, best_s = tuple(m[r] for r in roles), None
        for a in opts[0]:
            for b in opts[1]:
                for c in opts[2]:
                    sc = score((a, b, c))
                    if best_s is None or sc > best_s:
                        best, best_s = (a, b, c), sc
        cur_s = score(tuple(m[r] for r in roles))
        if best_s is not None and best_s > cur_s:
            for r, n in zip(roles, best):
                if m[r] != n:
                    changed[r] = (m[r], n)
                    m[r] = n
    # Spine, neck and head: MetaHuman-style rigs hang the skull on "Head_d" and keep
    # "Head" as an unweighted leaf under it. Turning the leaf moves nothing, so the
    # visible head just follows the chest. Use the copy that carries most of the skin.
    for r in ("spine", "chest", "neck", "head"):
        cur = m.get(r)
        if not cur:
            continue
        opts = _doubles(cur, names)
        if len(opts) < 2:
            continue
        if counts is None:
            counts = _weight_counts(armature_obj)
        taken = {v for k, v in m.items() if k != r}
        best = max((n for n in opts if n not in taken), key=lambda n: counts.get(n, 0), default=cur)
        if best != cur and counts.get(best, 0) > 2 * counts.get(cur, 0):
            changed[r] = (cur, best)
            m[r] = best
    return changed


def get_map(armature_obj, texts=None):
    names = [b.name for b in armature_obj.data.bones]
    m = soma_map(names) if detect_scheme(names) == "soma" else auto_map(names)
    resolve_doubles(armature_obj, m)
    if texts is not None and "cascadeur_lite_map.json" in texts:
        try:
            override = json.loads(texts["cascadeur_lite_map.json"].as_string())
            m.update({k: v for k, v in override.items() if v in names})
        except ValueError:
            pass
    return m


def missing_for_solver(m):
    need = ["hips", "thigh_L", "shin_L", "foot_L", "thigh_R", "shin_R", "foot_R"]
    return [r for r in need if r not in m]
