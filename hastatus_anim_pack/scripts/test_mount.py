import sys, numpy as np
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from cascadeur_lite import gamepack as gp, poses, mount
B = gp.Body(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'game_body', 'body.glb'))
L = gp.Limits(B)
for name in ("reen_guard_k",):
    P = poses.load("roman", name)
    e, rep = mount.forearm_entry(B, P, "L", limits=L)
    print(name, rep, mount.check_strap(B, P, e, "L", limits=L))
P = poses.load("roman", "reen_guard_k")
m = poses.measures(B, P)
hx, hz = m["hips_xz"]
for tgt in [(0.05, 1.30, 0.45), (0.0, 1.32, 0.50)]:
    pos = np.array([hx + tgt[0], tgt[1], hz + tgt[2]])
    P2, r = poses.reach(B, P, "L", pos, limits=L)
    P2 = mount.strap_wrist(B, P2, "L", L)
    e, rep = mount.forearm_entry(B, P2, "L", limits=L)
    print(tgt, {k: r[k] for k in ("wrist_error_mm", "elbow_flex_deg", "over_deg")}, rep, mount.check_strap(B, P2, e, "L", limits=L))
print(mount.entry_gd("aspis", e))
