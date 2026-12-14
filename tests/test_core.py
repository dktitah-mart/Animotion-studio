"""Core tests, numpy only: python3 -m pytest tests/test_core.py (or run directly)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "cascadeur_lite"))
from core import mass, contacts, flight, balance, kimodo  # noqa: E402
import mapping  # noqa: E402

FPS = 30.0


def test_mass_total_is_one():
    full = set(mass.SEGMENTS)
    t = mass.resolve_segments(full)
    assert abs(sum(f for f, _ in t.values()) - 1.0) < 1e-3
    # rig without spine/chest keeps 100 %
    t2 = mass.resolve_segments(full - {"spine", "chest"})
    assert abs(sum(f for f, _ in t2.values()) - 1.0) < 1e-3


def test_weapon_shifts_com():
    seg = {"hips": np.array([[[0, 0, 1], [0, 0, 1.1]]]),
           "hand_R": np.array([[[0.7, 0, 1.4], [0.8, 0, 1.4]]])}
    c0, _ = mass.centre_of_mass(seg, 80)
    c1, _ = mass.centre_of_mass(seg, 80, [("hand_R", 5.0, 1.0)])
    assert c1[0, 0] > c0[0, 0]


def test_contacts_and_flight():
    n = 60
    z = np.full(n, 0.1)
    z[20:36] = 0.3                       # foot in the air 20..35
    y = np.zeros(n)
    foot = np.stack([np.zeros(n), y, z], 1)
    c = contacts.detect({"foot_L": {"ankle": foot}}, FPS)["foot_L"]
    assert contacts.intervals(c) == [(0, 19), (36, 59)]
    inner, open_ = flight.flight_phases(c)
    assert inner == [(19, 36)] and open_ == []


def test_ballistic_correction_gives_gravity():
    n = 60
    t = np.arange(n) / FPS
    com = np.zeros((n, 3))
    com[:, 2] = 1.0
    a, b = 19, 36
    s = (np.arange(a, b + 1) - a) / (b - a)
    com[a:b + 1, 2] = 1.0 + 0.6 * np.sin(np.pi * s)        # floaty arc
    com[:, 1] = -0.5 * t                                     # walking forward
    contact = np.ones(n, bool)
    contact[a + 1:b] = False
    delta, rep, _ = flight.correct(com, contact, FPS, 9.81, blend=4)
    fixed = com + delta
    g = flight.estimate_gravity(fixed, a, b, FPS)
    assert abs(g - 9.81) < 0.05, g
    r = rep[0]
    assert r["apex_anim"] > r["apex_phys"]
    # endpoints of the flight are kept
    assert np.allclose(fixed[a], com[a]) and np.allclose(fixed[b], com[b])
    # the velocity jump at take-off shrinks a lot after the blend
    def jump(p):
        return np.linalg.norm((p[a + 1] - p[a]) - (p[a] - p[a - 1])) * FPS
    assert jump(fixed) < 0.4 * jump(com), (jump(fixed), jump(com))
    # a 4-frame push from standing still to 2.8 m/s is flagged as too hard
    assert r["too_hard"]
    _, rep8, _ = flight.correct(com, contact, FPS, 9.81, blend=12)
    assert rep8[0]["takeoff_extra_g"] < r["takeoff_extra_g"]


def test_balance():
    n = 10
    com = np.tile([0.0, 0.3, 1.0], (n, 1))   # 30 cm in front of the feet
    feet = {"foot_L": [np.tile([0.1, 0, 0], (n, 1)), np.tile([0.1, -0.1, 0], (n, 1))],
            "foot_R": [np.tile([-0.1, 0, 0], (n, 1)), np.tile([-0.1, -0.1, 0], (n, 1))]}
    cont = {"foot_L": np.ones(n, bool), "foot_R": np.ones(n, bool)}
    bad = balance.check(com, cont, feet, FPS)
    assert len(bad) == n and abs(bad[0][1] - 0.3) < 1e-6
    com[:, 1] = -0.05
    assert balance.check(com, cont, feet, FPS) == []


SOMA77 = ("Hips Spine1 Spine2 Chest Neck1 Neck2 Head HeadEnd Jaw LeftEye RightEye "
          "LeftShoulder LeftArm LeftForeArm LeftHand RightShoulder RightArm RightForeArm "
          "RightHand LeftLeg LeftShin LeftFoot LeftToeBase LeftToeEnd RightLeg RightShin "
          "RightFoot RightToeBase RightToeEnd").split()


def test_soma_mapping():
    names = ["Root"] + SOMA77
    assert mapping.detect_scheme(names) == "soma"
    m = mapping.get_map(type("A", (), {"data": type("D", (), {
        "bones": [type("B", (), {"name": n})() for n in names]})()})())
    assert m["thigh_L"] == "LeftLeg" and m["shin_L"] == "LeftShin"
    assert m["upper_arm_R"] == "RightArm" and m["toe_R"] == "RightToeBase"
    assert not mapping.missing_for_solver(m)
    # Mixamo keeps its own meaning of LeftLeg (= shin)
    mix = ["Hips", "LeftUpLeg", "LeftLeg", "LeftFoot", "RightUpLeg", "RightLeg", "RightFoot"]
    assert mapping.detect_scheme(mix) == "generic"
    assert mapping.auto_map(mix)["shin_L"] == "LeftLeg"


def test_kimodo_contacts(tmp=None):
    T = 10
    fc = np.zeros((T, 4))
    fc[:4, 0] = 1          # left heel
    fc[6:, 3] = 0.9        # right toe
    feet = kimodo.foot_contacts(fc)
    assert feet["foot_L"].tolist() == [True] * 4 + [False] * 6
    assert feet["foot_R"].sum() == 4
    six = np.zeros((T, 6))
    six[2, 2] = 1          # left toe end
    assert kimodo.foot_contacts(six)["foot_L"][2]
    assert kimodo.from_bits(kimodo.to_bits(feet["foot_L"])).tolist() == feet["foot_L"].tolist()
    al = kimodo.align(feet["foot_L"], first_frame=5, frames=list(range(3, 9)))
    assert al.tolist() == [False, False, True, True, True, True]
    import tempfile
    d = tempfile.mkdtemp()
    path = os.path.join(d, "clip.npz")
    np.savez(path, foot_contacts=fc, posed_joints=np.zeros((T, 77, 3)))
    assert kimodo.load_npz(path)["foot_R"].sum() == 4
    # Kimodo-SOMA77 six columns: toe end copies toe -> no warning
    six = np.zeros((T, 6))
    six[:4, :3] = 1
    six[6:, 3:] = 1
    info = {}
    np.savez(path, foot_contacts=six, posed_joints=np.zeros((T, 77, 3)))
    feet6 = kimodo.load_npz(path, info=info)
    assert "warning" not in info and feet6["foot_L"].sum() == 4 and feet6["foot_R"].sum() == 4
    # RomeVsPunic sim.py order (L toe, R toe, L heel, R heel, 0, 0) -> warning
    sim = np.zeros((T, 6))
    sim[:4, 0] = 1
    sim[6:, 1] = 1
    info = {}
    np.savez(path, foot_contacts=sim, posed_joints=np.zeros((T, 77, 3)))
    kimodo.load_npz(path, info=info)
    assert "order" in info["warning"]
    # AssetFurnace packed clip: no contacts -> None, not an error
    info = {}
    np.savez(path, quats=np.zeros((T, 77, 4), np.float16), joints0=np.zeros((77, 3)), hips=np.zeros((T, 3)))
    assert kimodo.load_npz(path, info=info) is None and info["kind"] == "packed"
    np.savez(path, foot_contacts=fc, posed_joints=np.zeros((T, 22, 3)))
    try:
        kimodo.load_npz(path)
        raise AssertionError("SMPL-X NPZ must be refused")
    except ValueError:
        pass


def test_animjson_resample():
    from core import animjson as aj
    ex = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "cascadeur_lite", "examples", "gladius_thrust.json")
    doc = aj.load(ex)
    assert aj.validate(doc) == []
    dense = aj.evaluate(doc)
    # curves pass through the keys
    for k in doc["keys"]:
        i = int(k["frame"]) - 1
        for n, v in k["p"].items():
            assert np.allclose(dense["p"][n][i], v, atol=1e-6), (n, k["frame"])
    # planted back foot never moves, front foot holds after landing
    assert np.ptp(dense["p"]["foot_R"], axis=0).max() < 1e-9
    assert np.ptp(dense["p"]["foot_L"][10:], axis=0).max() < 1e-9
    # densify to every frame, then simplify back: locked frames survive
    full = aj.bake(doc)
    assert len(full["keys"]) == 30
    small, info = aj.resample(full, n_keys=6)
    frames = [k["frame"] for k in small["keys"]]
    for f in (1, 3, 11, 30):              # ends, contact bounds, impact event
        assert f in frames, frames
    assert len(frames) == 6, frames
    tight, info2 = aj.resample(full, tol=0.005)
    assert info2["max_error_m"] <= 0.005 + 1e-9
    assert len(tight["keys"]) <= 30
    # simplified clip still keeps feet planted
    d2 = aj.evaluate(small)
    assert np.ptp(d2["p"]["foot_R"], axis=0).max() < 1e-9
    # too few keys requested: locked frames win, with a warning
    few, info3 = aj.resample(full, n_keys=2)
    assert len(few["keys"]) == len(info3["locked"]) and info3["warnings"]


def test_animjson_timing_and_poses():
    from core import animjson as aj
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    doc = aj.load(os.path.join(root, "cascadeur_lite", "examples", "gladius_thrust.json"))
    hs = aj.add_hitstop(doc, 11, 3)
    assert aj.validate(hs) == []
    assert aj.frame_range(hs) == (1, 33)
    d = aj.evaluate(hs)
    hand = d["p"]["hand_R"]
    assert np.allclose(hand[10], hand[11]) and np.allclose(hand[10], hand[13])  # frozen 11..14
    assert hs["contacts"]["foot_L"][1] == [11, 33]
    assert hs["events"][0]["frame"] == 11
    fast = aj.retime(doc, 0.5)
    assert aj.frame_range(fast) == (1, 16) and fast["events"][0]["frame"] == 6
    lib = os.path.join(root, "cascadeur_lite", "examples", "poses_legionary.json")
    k = aj.key_from_pose(lib, "guard", 5, root=(1, 2, 0), heading_deg=90, leg_length=1.8)
    hips = np.array(k["p"]["hips"])
    assert abs(hips[0] - 1) < 1e-6 and abs(hips[1] - 2) < 1e-6 and hips[2] > 1.5
    back = aj.world_to_pose({"p": {"hips": [1, 2, 0.9], "hand_R": [1, 1.5, 1.2]}})
    assert back["p"]["hand_R"] == [0.0, -0.5, 1.2]
    bad = dict(doc, keys=[{"frame": 1, "p": {"knee": [0, 0, 0]}}])
    assert aj.validate(bad)


def test_impact_reaction_modes():
    from core import animjson as aj, impact
    root = os.path.join(os.path.dirname(__file__), "..")
    att = aj.load(os.path.join(root, "cascadeur_lite", "examples", "gladius_thrust.json"))
    lib = os.path.join(root, "cascadeur_lite", "examples", "poses_legionary.json")
    ev = impact.find_event(att)
    seen = {}
    for kind, gain in (("thrust", 1.0), ("bash", 1.6), ("bash", 3.0)):
        e = dict(ev, kind=kind)
        a2, v, info = impact.hit(att, None, e, gain, "auto", "guard", lib)
        assert aj.validate(v) == [] and aj.validate(a2) == []
        assert info["max_error_m"] < 0.02
        seen[(kind, gain)] = info["mode"]
        # victim holds during hit-stop, attacker got the same hit-stop
        hs = int(e.get("hitstop", 0) or 0)
        assert info["reaction_start"] == e["frame"] + hs
        assert aj.frame_range(a2)[1] >= aj.frame_range(v)[1]
        types = {x["type"] for x in v["events"]}
        assert "hit_received" in types
    assert seen[("thrust", 1.0)] == "sway"
    assert seen[("bash", 1.6)] == "step"
    assert seen[("bash", 3.0)] == "fall"
    # impulse grows with gain, lean goes away from the hit
    i1 = impact.impulse(att, dict(ev, kind="thrust"), 80, 1.0)
    i2 = impact.impulse(att, dict(ev, kind="thrust"), 80, 2.0)
    assert abs(i2["impulse_Ns"] / i1["impulse_Ns"] - 2.0) < 1e-6


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)
