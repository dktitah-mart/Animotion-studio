"""Write the armature's animation back as a Kimodo NPZ (SOMA77), so a cleaned clip goes
straight into Kimodo tools (studio, kimodo_prep.py, kimodo_move.py --from-npz).

Keys written, like Kimodo's own output: global_rot_mats [T,77,3,3] (rotation of each joint
relative to the T-pose, world), local_rot_mats [T,77,3,3] (G_parent^T G), posed_joints
[T,77,3] (metres), root_positions [T,3], foot_contacts [T,6] (L heel, L toe, L toe end,
R heel, R toe, R toe end). Y up, as Kimodo and glTF. The armature's rest pose must be
Kimodo's T-pose: true for the GLB from kimodo_move.py and for a Kimodo BVH.
"""
import numpy as np

from .core import kimodo, contacts as ccontacts

# Blender (Z up) <- glTF / Kimodo (Y up): v_blender = C @ v_kimodo
C = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])


def missing(arm):
    names = set(b.name for b in arm.data.bones)
    return [n for n in kimodo.SOMA77 if n not in names]


def sample(context, arm, frames, m_per_bu=1.0):
    """(G, X) for the SOMA77 joints on the given frames, Kimodo axes, metres."""
    sc = context.scene
    W = arm.matrix_world
    pbs = arm.pose.bones
    bones = [pbs[n] for n in kimodo.SOMA77]
    rest = [np.array((W @ pb.bone.matrix_local).to_3x3().normalized()) for pb in bones]
    rest_inv = [r.T for r in rest]
    G = np.zeros((len(frames), 77, 3, 3))
    X = np.zeros((len(frames), 77, 3))
    for i, f in enumerate(frames):
        sc.frame_set(f)
        for j, pb in enumerate(bones):
            Mw = np.array((W @ pb.matrix).to_3x3().normalized())
            G[i, j] = C.T @ (Mw @ rest_inv[j]) @ C
            X[i, j] = C.T @ np.array(W @ pb.head) * m_per_bu
    return G, X


def foot_bits(X, feet, fps, height_tol=0.05, speed_tol=0.5):
    """Split each foot's contact into heel (ankle joint) and toe (toe base) bits, as Kimodo
    labels them. feet: {"foot_L": bool[T], "foot_R": bool[T]} (None: found from the motion)."""
    out = []
    for side, foot in (("L", "Left"), ("R", "Right")):
        ank = X[:, kimodo.SOMA77.index(foot + "Foot")]
        toe = X[:, kimodo.SOMA77.index(foot + "ToeBase")]
        bits = []
        for p, tol in ((ank, height_tol + 0.05), (toe, height_tol)):
            y = p[:, 1]
            v = np.gradient(p[:, [0, 2]], axis=0) * fps
            low = y - min(0.0, float(np.percentile(y, 2))) < tol
            bits.append(low & (np.linalg.norm(v, axis=1) < speed_tol))
        heel, tip = bits
        mask = feet.get("foot_" + side) if feet else None
        if mask is None:
            mask = ccontacts._clean(heel | tip, min_len=2)
        else:
            mask = np.asarray(mask, dtype=bool)[:len(X)]
        if feet and ("heel_" + side) in feet and ("toe_" + side) in feet:
            # Kimodo's own heel/toe labels (loaded with the clip): keep them as they were
            h = np.asarray(feet["heel_" + side], dtype=bool)[:len(X)]
            t = np.asarray(feet["toe_" + side], dtype=bool)[:len(X)]
            out += [mask & h, mask & t]
            continue
        none = mask & ~heel & ~tip                # in contact but neither point is low and still
        out += [mask & (heel | none), mask & (tip | none)]
    return kimodo.contacts_6(*out)


def export_npz(context, arm, path, frames=None, feet=None, fps=None, m_per_bu=1.0):
    miss = missing(arm)
    if miss:
        raise ValueError("Kimodo NPZ needs the SOMA77 skeleton; missing bones: " +
                         ", ".join(miss[:6]) + ("..." if len(miss) > 6 else ""))
    sc = context.scene
    if frames is None:
        frames = list(range(sc.frame_start, sc.frame_end + 1))
    if fps is None:
        fps = sc.render.fps / sc.render.fps_base
    keep = sc.frame_current
    G, X = sample(context, arm, frames, m_per_bu)
    sc.frame_set(keep)
    fc = foot_bits(X, feet, fps)
    np.savez(path, global_rot_mats=G.astype(np.float32), posed_joints=X.astype(np.float32),
             local_rot_mats=kimodo.local_from_global(G).astype(np.float32),
             root_positions=X[:, 0].astype(np.float32), foot_contacts=fc)
    return {"path": path, "frames": [frames[0], frames[-1]], "n_frames": len(frames),
            "contacts": {k: len(ccontacts.intervals(fc[:, i] | fc[:, i + 1]))
                         for k, i in (("foot_L", 0), ("foot_R", 3))}}
