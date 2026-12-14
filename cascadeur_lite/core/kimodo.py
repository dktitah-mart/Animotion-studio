"""Kimodo (NVIDIA text-to-motion) helpers that need only numpy.

Kimodo NPZ keys used here (see Kimodo docs, "Output formats"):
  foot_contacts [T, 4]: left heel, left toe, right heel, right toe
  (some exports carry 6 columns: L heel, L toe, L toe end, R heel, R toe,
  R toe end). Values are 0/1 or probabilities.
Only the SOMA models are supported; SMPL-X output is not, its model
licence is research-only.
"""
import numpy as np

# Kimodo somaskel77 joint order and parent indices (kimodo/skeleton/definitions.py,
# same order as the "Root"-less BVH and as Kimodo's NPZ arrays)
SOMA77 = ['Hips', 'Spine1', 'Spine2', 'Chest', 'Neck1', 'Neck2', 'Head', 'HeadEnd', 'Jaw', 'LeftEye', 'RightEye', 'LeftShoulder', 'LeftArm', 'LeftForeArm', 'LeftHand', 'LeftHandThumb1', 'LeftHandThumb2', 'LeftHandThumb3', 'LeftHandThumbEnd', 'LeftHandIndex1', 'LeftHandIndex2', 'LeftHandIndex3', 'LeftHandIndex4', 'LeftHandIndexEnd', 'LeftHandMiddle1', 'LeftHandMiddle2', 'LeftHandMiddle3', 'LeftHandMiddle4', 'LeftHandMiddleEnd', 'LeftHandRing1', 'LeftHandRing2', 'LeftHandRing3', 'LeftHandRing4', 'LeftHandRingEnd', 'LeftHandPinky1', 'LeftHandPinky2', 'LeftHandPinky3', 'LeftHandPinky4', 'LeftHandPinkyEnd', 'RightShoulder', 'RightArm', 'RightForeArm', 'RightHand', 'RightHandThumb1', 'RightHandThumb2', 'RightHandThumb3', 'RightHandThumbEnd', 'RightHandIndex1', 'RightHandIndex2', 'RightHandIndex3', 'RightHandIndex4', 'RightHandIndexEnd', 'RightHandMiddle1', 'RightHandMiddle2', 'RightHandMiddle3', 'RightHandMiddle4', 'RightHandMiddleEnd', 'RightHandRing1', 'RightHandRing2', 'RightHandRing3', 'RightHandRing4', 'RightHandRingEnd', 'RightHandPinky1', 'RightHandPinky2', 'RightHandPinky3', 'RightHandPinky4', 'RightHandPinkyEnd', 'LeftLeg', 'LeftShin', 'LeftFoot', 'LeftToeBase', 'LeftToeEnd', 'RightLeg', 'RightShin', 'RightFoot', 'RightToeBase', 'RightToeEnd']
SOMA77_PARENTS = [-1, 0, 1, 2, 3, 4, 5, 6, 6, 6, 6, 3, 11, 12, 13, 14, 15, 16, 17, 14, 19, 20, 21, 22, 14, 24, 25, 26, 27, 14, 29, 30, 31, 32, 14, 34, 35, 36, 37, 3, 39, 40, 41, 42, 43, 44, 45, 42, 47, 48, 49, 50, 42, 52, 53, 54, 55, 42, 57, 58, 59, 60, 42, 62, 63, 64, 65, 0, 67, 68, 69, 70, 0, 72, 73, 74, 75]


def local_from_global(G, parents=None):
    """Kimodo local_rot_mats from global_rot_mats: L_j = G_parent^T G_j, L_root = G_root."""
    parents = SOMA77_PARENTS if parents is None else parents
    G = np.asarray(G)
    L = G.copy()
    for j, p in enumerate(parents):
        if p >= 0:
            L[..., j, :, :] = np.swapaxes(G[..., p, :, :], -1, -2) @ G[..., j, :, :]
    return L


def contacts_6(heel_L, toe_L, heel_R, toe_R):
    """Per-point masks -> Kimodo-SOMA77 foot_contacts [T, 6]
    (L heel, L toe, L toe end, R heel, R toe, R toe end; toe end copies toe)."""
    return np.stack([heel_L, toe_L, toe_L, heel_R, toe_R, toe_R], axis=1).astype(bool)


def foot_contacts(arr, threshold=0.5):
    """[T, 4] or [T, 6] contact labels -> {"foot_L", "foot_R"} (bool[T], heel or toe down)
    plus "heel_L", "toe_L", "heel_R", "toe_R": which point of the foot is down, used by Fix
    to pin the heel or the toe and keep the foot's roll."""
    a = np.asarray(arr, dtype=float)
    if a.ndim != 2 or a.shape[1] not in (4, 6):
        raise ValueError(f"foot_contacts must be [T, 4] or [T, 6], got {a.shape}")
    on = a > threshold
    half = a.shape[1] // 2
    out = {"foot_L": on[:, :half].any(axis=1), "foot_R": on[:, half:].any(axis=1)}
    for side, k in (("L", 0), ("R", half)):
        out["heel_" + side] = on[:, k]
        out["toe_" + side] = on[:, k + 1:k + half].any(axis=1)
    return out


def order_warning(arr, threshold=0.5):
    """Kimodo-SOMA77 writes 6 columns [L heel, L toe, L toe end, R heel, R toe, R toe end],
    toe end copying toe. If a 6-column file breaks that, its columns are in another order
    (e.g. RomeVsPunic's ragdoll sim.py: L toe, R toe, L heel, R heel, 0, 0) and the feet
    would be mixed up. Returns a message, or None if the file looks like Kimodo's."""
    a = np.asarray(arr, dtype=float) > threshold
    if a.ndim != 2 or a.shape[1] != 6 or not a.any():
        return None
    if (a[:, 1] != a[:, 2]).any() or (a[:, 4] != a[:, 5]).any():
        return ("foot_contacts columns are not in Kimodo's order [L heel, L toe, L toe end, "
                "R heel, R toe, R toe end]; left/right may be mixed up")
    return None


def load_npz(path, threshold=0.5, info=None):
    """Read foot contacts from a Kimodo NPZ. Never unpickles objects.

    Returns {"foot_L", "foot_R"} masks, or None when the file has no contacts
    (AssetFurnace's packed clips: quats + joints0 + hips); the caller then
    finds contacts from the motion. `info` (a dict) gets "kind" and "warning"."""
    info = {} if info is None else info
    with np.load(path, allow_pickle=False) as z:
        files = set(z.files)
        n_joints = z["posed_joints"].shape[-2] if "posed_joints" in files else None
        if n_joints == 22:
            raise ValueError("this NPZ is from Kimodo-SMPLX, which is not supported "
                             "(research-only licence); use a Kimodo-SOMA model")
        info["kind"] = "packed" if "quats" in files else "kimodo"
        if "foot_contacts" not in files:
            if not files & {"quats", "global_rot_mats", "posed_joints"}:
                raise KeyError("no Kimodo motion in this NPZ (quats or global_rot_mats)")
            info["warning"] = "no foot contacts in this NPZ; contacts will be found from the motion"
            return None
        fc = z["foot_contacts"]
    if fc.ndim == 3:   # [1, T, C] batch dimension
        fc = fc[0]
    w = order_warning(fc, threshold)
    if w:
        info["warning"] = w
    return foot_contacts(fc, threshold)


def to_bits(mask):
    return "".join("1" if v else "0" for v in mask)


def from_bits(bits):
    return np.array([c == "1" for c in bits], dtype=bool)


def align(mask, first_frame, frames):
    """Map a clip-local mask (index 0 = first_frame) onto scene frames."""
    out = np.zeros(len(frames), dtype=bool)
    for i, f in enumerate(frames):
        k = f - first_frame
        if 0 <= k < len(mask):
            out[i] = mask[k]
    return out
