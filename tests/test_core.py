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


def test_strikes_phased():
    # 0.15: phased strikes: the hand is fastest on the contact frame (or a frame before it
    # for a cut that goes on through), the pelvis peaks earlier than the hand, there is a
    # wind-up away from the target first, and the arm is straight from the shoulder at contact
    from core import animjson as aj, strikes
    for kind in strikes.KINDS:
        d = strikes.make_strike(kind)
        assert aj.validate(d) == [], kind
        ev = d["events"][0]
        C, pt = int(ev["frame"]), ev["point"]
        fr, v = strikes.speed_profile(d, pt)
        pk = int(fr[v.argmax()])
        assert C - 1 <= pk <= C, (kind, pk, C)
        assert v.max() > 4.5, (kind, v.max())
        frh, vh = strikes.speed_profile(d, "hips")
        assert int(frh[vh.argmax()]) < pk, kind
        dn = aj.evaluate(d)
        fl = list(dn["frames"])
        A = d["phases"]["anticipation"][1]
        hips = dn["p"]["hips"]
        assert hips[fl.index(A)][1] > hips[0][1] + 0.04, kind          # weight back first
        small = kind == "shield_backhand"         # 0.30: a short step, the swing does the work
        assert hips[fl.index(C)][1] < hips[0][1] - (0.08 if small else 0.2), kind   # then the lunge
        sh = dn["p"]["shoulder_" + pt[-1]][fl.index(C)]
        hand = dn["p"][pt][fl.index(C)]
        assert np.linalg.norm(hand - sh) > 0.8 * d["rig"]["arm_length"], kind
        ff = dn["p"]["foot_L"]
        assert ff[fl.index(C)][1] < ff[0][1] - (0.12 if small else 0.25), kind  # the front foot stepped
    big = strikes.make_strike("thrust", leg_length=1.0)
    assert abs(big["rig"]["leg_length"] - 1.0) < 1e-9


def test_strike_orient_and_stance():
    from core import strikes, stance, animjson as aj
    for kind in strikes.KINDS:
        d = strikes.make_strike(kind)
        hand = "hand_" + strikes._SPEC[kind]["side"]
        for k in d["keys"]:
            o = k["orient"]
            assert abs(np.linalg.norm(o[hand]["fwd"]) - 1) < 1e-3 and "head" in o
        if kind == "cut":       # at contact the blade crosses the swing: the edge leads
            C = d["phases"]["contact"]
            k = next(k for k in d["keys"] if k["frame"] == C)
            V = np.array(strikes._SPEC["cut"]["contact_dir"], float)
            V /= np.linalg.norm(V)
            assert abs(float(np.dot(k["orient"]["hand_R"]["fwd"], V))) < 0.1
        # orient between keys: unit and in between
        mid = aj.orient_at({"keys": d["keys"][::5]}, d["keys"][2]["frame"])
        assert abs(np.linalg.norm(mid[hand]["fwd"]) - 1) < 1e-3
    lib = aj.load(os.path.join(os.path.dirname(__file__), "..", "cascadeur_lite", "examples",
                               "poses_legionary.json"))
    g = lib["poses"]["guard"]
    pl = stance.plant(g)
    for s_ in "LR":
        assert abs(pl["p"]["foot_" + s_][2] - stance.SOLE) < 1e-6
    assert pl["_drop"] > 0.02           # the library guard's rear leg could not reach the floor
    out = stance.make_idle(g, 1, 60, react_at=30)
    ks = out["keys"]
    hz = [k["p"]["hips"][2] for k in ks[:28]]
    assert max(hz) - min(hz) > 0.004    # it moves
    for s_ in "LR":                     # feet never move
        assert len({tuple(k["p"]["foot_" + s_]) for k in ks}) == 1
    assert ks[-1]["p"]["hand_L"][1] < ks[20]["p"]["hand_L"][1] - 0.05   # the shield goes forward
    doc = stance.idle_doc(g, 1, 40, react_at=20, leg_length=0.95)
    assert not aj.validate(doc)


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


def _stand_speed(doc):
    from core import animjson as aj
    """Largest foot speed (m/s) on frames where the clip says the foot stands."""
    dn = aj.evaluate(doc)
    masks = aj.contact_masks(doc, dn["frames"])
    worst = 0.0
    for e in ("foot_L", "foot_R"):
        v = np.linalg.norm(np.diff(dn["p"][e], axis=0), axis=1) * 30.0
        m = masks.get(e)
        if m is None:
            continue
        for i in range(len(v)):
            if m[i] and m[i + 1]:
                worst = max(worst, float(v[i]))
    return worst


def _template(kind):
    import json
    ex = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cascadeur_lite", "examples")
    return json.load(open(os.path.join(ex, "strike_%s.json" % kind)))


def test_016_lock_stitch_warp():
    from core import footlock, stitch, warp, animjson as aj
    t, c = _template("thrust"), _template("cut")
    # foot locking keeps standing feet still and the doc valid
    d, rep = footlock.lock_feet(t)
    aj.validate(d)
    assert _stand_speed(d) < 0.02
    assert rep["hips_drop_m"] < 0.08
    # stitching finds the join late in the first clip and early in the second
    s, info = stitch.stitch(t, c)
    aj.validate(s)
    nt = len(aj.evaluate(t)["frames"])
    assert info["exit"] >= 0.5 * nt and info["cost"] < 0.5
    assert _stand_speed(s) < 0.02
    dn = aj.evaluate(s)
    hv = np.linalg.norm(np.diff(dn["p"]["hips"], axis=0), axis=1) * 30.0
    assert hv.max() < 3.0                      # no jump of the hips at the seam
    # warping puts the hand at the asked distance and angle, feet stay planted
    fr = list(aj.evaluate(t)["frames"])
    for dist, ang in ((1.4, 30.0), (0.9, -30.0)):
        w, r = warp.warp(t, distance=dist, angle_deg=ang)
        aj.validate(w)
        assert abs(r["distance_to_m"] - dist) < 1e-3
        assert _stand_speed(w) < 0.02
        assert r["hips_drop_m"] < 0.08
        assert abs(r["stance_change_m"]) < 0.05


def test_017_walk_and_breath():
    from core import gait
    from core import animjson as aj
    import json as _json
    EX = os.path.join(os.path.dirname(__file__), "..", "cascadeur_lite", "examples")
    w = gait.make_walk(in_place=True)
    aj.validate(w)
    k = w["keys"]
    # loops: the last key equals the first
    for n_, v in k[0]["p"].items():
        assert np.abs(np.array(v) - np.array(k[-1]["p"][n_])).max() < 1e-6
    # travelling: a foot in a contact range keeps a fixed heel or ball (no skate)
    t = gait.make_walk(in_place=False)
    for s in "LR":
        for a, b in t["contacts"]["foot_" + s]:
            if b - a < 5:
                continue
            ys = [t["keys"][f - 1]["p"]["foot_" + s][1] for f in range(a, b + 1)]
            assert max(ys) - min(ys) < 0.08          # only the foot roll moves the point
    zs = [max(kk["p"]["foot_L"][2], kk["p"]["foot_R"][2]) for kk in t["keys"]]
    assert max(zs) < 0.2
    assert 0.9 < t["walk"]["speed_mps"] < 1.4
    # breathing stances loop and breathe
    lib = _json.load(open(os.path.join(EX, "poses_legionary.json")))
    for st in ("ease", "guard"):
        d = gait.make_breath(st, pose=lib["poses"]["guard"])
        aj.validate(d)
        cz = [kk["p"]["chest"][2] - kk["p"]["hips"][2] for kk in d["keys"]]
        assert 0.012 < max(cz) - min(cz) < 0.04       # the chest rises against the hips
        assert abs(cz[0] - cz[-1]) < 1e-6


def test_018_load():
    from core import gait, load
    from core import animjson as aj
    assert abs(load.pandolf(70, 0, 0) - 105.0) < 1e-6           # 1.5 W at rest, no load
    assert load.pandolf(70, 26, 1.1) > load.pandolf(70, 0, 1.1)
    e0, eb, em = load.effects(None), load.effects("battle"), load.effects("march")
    assert e0["trunk_lean_deg"] == 0 and e0["stance_frac"] == 0.62
    assert 0 < eb["trunk_lean_deg"] < em["trunk_lean_deg"] <= 18.0
    assert eb["side_bend_deg"] > 0                                 # shield left: bends right
    assert eb["shield_L"] and not em["shield_L"]                   # on the march it is slung
    w0 = gait.make_walk()
    for kit in ("battle", "march"):
        w = gait.make_walk(load=kit)
        aj.validate(w)
        k = w["keys"]
        for n_, v in k[0]["p"].items():                           # still loops
            assert np.abs(np.array(v) - np.array(k[-1]["p"][n_])).max() < 1e-6
        spm = lambda d: 60.0 / (d["walk"]["cycle_s"] / 2)
        assert spm(w) > spm(w0)                                    # quicker steps under load
        assert w["walk"]["step_m"] < w0["walk"]["step_m"]
        hz = lambda d: [kk["p"]["hips"][2] for kk in d["keys"]]
        # 0.37: the load dips the hips at weight acceptance (lower on average, lowest at the
        # double support) but the standing knee still straightens at mid-stance (same top)
        assert np.mean(hz(w)) < np.mean(hz(w0)) - 0.005
        assert min(hz(w)) < min(hz(w0)) - 0.01
        assert abs(max(hz(w)) - max(hz(w0))) < 0.002
        lean = lambda d: np.mean([kk["p"]["chest"][1] - kk["p"]["hips"][1] for kk in d["keys"]])
        assert lean(w) < lean(w0)                                  # chest ahead of the hips (-Y)
        assert w["load"]["metabolic_w"] > 0 and w["load"]["breaths_per_min"] > 12
    # the shield hand rides with the chest, it does not swing
    w = gait.make_walk(load="battle")
    rel = np.array([np.array(kk["p"]["hand_L"]) - np.array(kk["p"]["chest"]) for kk in w["keys"]])
    rel0 = np.array([np.array(kk["p"]["hand_L"]) - np.array(kk["p"]["chest"]) for kk in w0["keys"]])
    assert np.ptp(rel[:, 1]) < 0.4 * np.ptp(rel0[:, 1])
    # out of breath after a march: more and deeper breaths than at rest
    r0 = gait.make_breath("ease", load="battle", exertion=0.0)
    r1 = gait.make_breath("ease", load="battle", exertion=1.0)
    assert r1["breath"]["breaths_per_loop"] > r0["breath"]["breaths_per_loop"]
    amp = lambda d: np.ptp([kk["p"]["chest"][2] - kk["p"]["hips"][2] for kk in d["keys"]])
    assert amp(r1) > amp(r0)


def test_019_variation():
    from core import gait
    from core import animjson as aj
    d = gait.make_walk(cycles=4, variation=1.0, seed=3)
    aj.validate(d)
    k = d["keys"]
    assert d["frame_range"] == [1, 4 * d["walk"]["frames_per_cycle"] + 1]
    for n_, v in k[0]["p"].items():                                   # the 4 cycles loop
        assert np.abs(np.array(v) - np.array(k[-1]["p"][n_])).max() < 1e-6
    t = gait.make_walk(cycles=4, variation=1.0, seed=3, in_place=False)
    mids, spans = [], []
    for a, b in t["contacts"]["foot_L"]:
        if b - a < 10:
            continue
        ys = [t["keys"][f - 1]["p"]["foot_L"][1] for f in range(a, b + 1)]
        spans.append(max(ys) - min(ys))
        mids.append(t["keys"][(a + b) // 2 - 1]["p"]["foot_L"])
    assert max(spans) < 0.08                                          # no skating
    mids = np.array(mids)
    widths = mids[:, 0]
    steps = np.diff(mids[:, 1])
    assert np.ptp(widths) > 0.004 and np.ptp(widths) < 0.06           # steps differ, a little
    assert np.ptp(steps) > 0.005 and np.all(np.abs(steps + 2 * t["walk"]["step_m"]) < 0.1)
    # arm swing differs between cycles
    n = t["walk"]["frames_per_cycle"]
    hy = [np.ptp([kk["p"]["hand_R"][1] - kk["p"]["chest"][1] for kk in k[c * n:(c + 1) * n]])
          for c in range(4)]
    assert np.ptp(hy) > 0.005
    # the same seed gives the same clip, variation 0 gives the plain cycle repeated
    assert gait.make_walk(cycles=4, variation=1.0, seed=3)["keys"][50] == k[50]
    z = gait.make_walk(cycles=2, variation=0.0)
    n = z["walk"]["frames_per_cycle"]
    assert np.abs(np.array(z["keys"][5]["p"]["hand_L"]) - np.array(z["keys"][5 + n]["p"]["hand_L"])).max() < 1e-6


def test_020_secondary():
    import copy
    from core import gait, secondary
    base = gait.make_walk(load="battle")
    d = secondary.overlap(copy.deepcopy(base), 1.0)
    k, k0 = d["keys"], base["keys"]
    for n_, v in k[0]["p"].items():                                   # still loops
        assert np.abs(np.array(v) - np.array(k[-1]["p"][n_])).max() < 1e-6
    off = np.array([np.array(a["p"]["head"]) - np.array(b["p"]["head"]) for a, b in zip(k, k0)])
    mx = np.linalg.norm(off, axis=1).max()
    assert 0.003 < mx <= 0.0351                                       # felt, but bounded
    # in place or walking forward: the same follow-through (steady speed adds no drag)
    t = secondary.overlap(gait.make_walk(load="battle", in_place=False), 1.0)
    assert abs(t["secondary"]["overlap"]["max_offset_m"]["head"] - mx) < 0.003
    # props: a scabbard swings a few degrees, a held shield lags the turn, both loop
    secondary.props(d, kit="battle")
    sc, sh = d["props"]["scabbard"], d["props"]["shield"]
    assert 1.0 < sc["swing_deg_max"] < 25.0 and 0.5 < sh["lag_deg_max"] < 20.0
    for pr in (sc, sh):
        tr = pr["track"]
        assert len(tr) == len(k)
        assert np.abs(np.array(tr[0]["q"]) - np.array(tr[-1]["q"])).max() < 1e-6
        assert max(np.abs(np.array(tr[i]["q"]) - np.array(tr[i + 1]["q"])).max()
                   for i in range(len(tr) - 1)) < 0.05                # no pops
    assert "shield" not in secondary.props(gait.make_walk(load="march"), kit="march")["props"]


def test_021_speed():
    """Froude speeds: the default walk is unchanged, faster walks take longer quicker steps,
    the jog has a flight phase and a spring-mass pelvis, and everything still loops."""
    from core import gait
    w = gait.make_walk()
    assert w["walk"]["gait"] == "walk" and abs(w["walk"]["speed_mps"] - 1.13) < 0.02
    b = gait.make_walk(gait="brisk")
    j = gait.make_walk(gait="jog")
    assert w["walk"]["speed_mps"] < b["walk"]["speed_mps"] < j["walk"]["speed_mps"]
    assert w["walk"]["step_m"] < b["walk"]["step_m"] < j["walk"]["step_m"]
    cad = lambda d: 2 * 60 / d["walk"]["cycle_s"]
    assert cad(w) < cad(b) < cad(j) and 150 < cad(j) < 180
    assert not b["walk"]["running"] and j["walk"]["running"] and j["walk"]["froude"] > 0.5
    assert gait.make_walk(speed=2.6)["walk"]["running"]
    on = lambda d, s: {f for a, z in d["contacts"]["foot_" + s] for f in range(a, z + 1)}
    for d, flight in ((w, False), (b, False), (j, True)):
        n = d["frame_range"][1]
        air = [f for f in range(1, n + 1) if f not in on(d, "L") and f not in on(d, "R")]
        assert bool(air) == flight, (d["walk"]["gait"], air)
        assert np.allclose(d["keys"][0]["p"]["hips"], d["keys"][-1]["p"]["hips"])
    # running: the pelvis is lowest while a foot is down, highest in the flight
    z = {k["frame"]: k["p"]["hips"][2] for k in j["keys"]}
    lo = min(z, key=z.get)
    assert lo in on(j, "L") | on(j, "R")
    # bent arms: the hand is well short of the arm's length below the shoulder
    k = j["keys"][0]["p"]
    assert np.linalg.norm(np.subtract(k["hand_L"], k["shoulder_L"])) < 0.9 * j["rig"]["arm_length"]
    # stance feet stay put when travelling
    jt = gait.make_walk(gait="jog", in_place=False)
    for a, z_ in jt["contacts"]["foot_L"]:
        ys = [jt["keys"][f - 1]["p"]["foot_L"][1] for f in range(a, min(z_, a + 4) + 1)]
        assert np.ptp(ys) < 0.01, ys
    # a loaded jog is slower and leans more
    jl = gait.make_walk(gait="jog", load="battle")
    assert jl["walk"]["speed_mps"] < j["walk"]["speed_mps"]


def test_022_transitions():
    """0.22: start, stop and turn join the walk at its first frame; stance feet stay put in
    the world; the turn ends turned by its angle; the legs never over-stretch."""
    import math
    from core import gait, transitions as tr
    w = gait.make_walk()
    def rel(k):
        h = np.array(k["p"]["hips"])
        return {n: np.array(x) - h for n, x in k["p"].items()}, h[2]
    def world(d, i, p):
        x, y, yaw = d["root"][i]
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array(p) + np.array([x, y, 0])
    rw, zw = rel(w["keys"][0])
    for kind, ang in (("start", 0), ("stop", 0), ("turn", 90), ("turn", -45), ("turn", 180)):
        d = tr.make_transition(kind, angle=ang)
        ks = d["keys"]
        joins = {"start": [len(ks) - 1], "stop": [0], "turn": [0, len(ks) - 1]}[kind]
        for j in joins:
            r, z = rel(ks[j])
            assert abs(z - zw) < 1e-3, (kind, j, z, zw)
            # the head may already lead into the turn (0.3 s ahead), a few mm
            assert max(np.linalg.norm(r[n] - rw[n]) for n in rw) < 0.008, (kind, j)
        # the root ends turned by the angle; the stop ends still
        assert abs(d["root"][-1][2] - (ang if kind == "turn" else 0.0)) < 1e-6
        if kind == "stop":
            a, b = np.array(d["root"][-2][:2]), np.array(d["root"][-1][:2])
            assert np.linalg.norm(a - b) < 1e-3
            kl = ks[-1]["p"]
            assert abs(np.linalg.norm(np.subtract(kl["foot_L"], kl["foot_R"])[:2]) - 0.17) < 0.03
        # stance feet: no more slide than the steady walk's heel and toe roll
        for s in "LR":
            for a, b in d["contacts"]["foot_" + s]:
                if b - a < 3:
                    continue
                pts = np.array([world(d, f - 1, ks[f - 1]["p"]["foot_" + s]) for f in range(a, b + 1)])
                assert np.ptp(pts[:, :2], axis=0).max() < 0.06, (kind, ang, s, a, b)
        # legs within reach
        for i, k in enumerate(ks):
            hp = np.array(k["p"]["hips"])
            for s, dx in (("L", 0.1), ("R", -0.1)):
                assert np.linalg.norm(np.array(k["p"]["foot_" + s]) - hp) < 0.98, (kind, i)
    # the start: both feet down at first, the first step is the left one
    d = tr.make_transition("start")
    assert d["contacts"]["foot_L"][0][0] == 1 and d["contacts"]["foot_R"][0][0] == 1
    assert d["contacts"]["foot_L"][0][1] < d["contacts"]["foot_R"][0][1]
    # loads and the brisk walk carry over; running gaits are refused
    tr.make_transition("turn", angle=60, load="battle")
    tr.make_transition("stop", gait="brisk")
    try:
        tr.make_transition("start", gait="jog")
        raise AssertionError("jog start should be refused")
    except ValueError:
        pass


def test_023_ground():
    """0.23: slopes and stairs: feet flat on the ground under them, the swing foot clears the
    stair nosings, uphill is slower with shorter steps and more lean, the clip still loops."""
    import math
    from core import gait, transitions as tr

    def qm(q):
        w, x, y, z = q
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    heel, ball = np.array([0, 0.07, -gait.SOLE]), gait.BALL
    flat = gait.make_walk()
    lean = lambda d: np.subtract(d["keys"][0]["p"]["chest"], d["keys"][0]["p"]["hips"])[1]
    for kw in ({"slope": 10}, {"slope": -10}, {"stairs": "up"}, {"stairs": "down"}):
        d = gait.make_walk(in_place=False, cycles=3, **kw)
        g = d["walk"]["ground"]
        ks = d["keys"]
        # the first left flat-foot point sets the ground
        sl = -math.sin(math.radians(g["slope_deg"])) * math.cos(math.radians(6.0))  # flat foot, toes out
        y0 = next(k["p"]["foot_L"][1] for k in ks if abs(qm(k["q"]["foot_L"])[2, 1] - sl) < 1e-5)
        ahead = {"up": 0.21, "down": 0.16}.get(g["mode"])

        def surf(y):
            if g["kind"] == "slope":
                return -g["grade"] * y
            return g["rise_signed"] * (math.floor((y0 - y - ahead) / g["tread"]) + 1)
        for s in "LR":
            on = {f for a, b in d["contacts"]["foot_" + s] for f in range(a, b + 1)}
            for k in ks:
                pt = np.array(k["p"]["foot_" + s])
                R = qm(k["q"]["foot_" + s])
                for v in (heel, ball):
                    q = pt + R @ v
                    c = q[2] - surf(q[1])
                    assert c > -0.004, (kw, s, k["frame"], c)
                    # flat on the ground while the foot is flat
                    if k["frame"] in on and abs(R[2, 1] - sl) < 1e-5:
                        assert abs(c) < 0.004, (kw, s, k["frame"], c)
        # in place: loops, the body over the origin
        di = gait.make_walk(**kw)
        assert np.allclose(di["keys"][0]["p"]["hips"], di["keys"][-1]["p"]["hips"])
        assert abs(di["keys"][0]["p"]["hips"][1]) < 0.05
    up, down = gait.make_walk(slope=10), gait.make_walk(slope=-10)
    assert up["walk"]["speed_mps"] < down["walk"]["speed_mps"] < flat["walk"]["speed_mps"] + 0.2
    assert up["walk"]["step_m"] < flat["walk"]["step_m"]
    assert lean(up) < lean(flat)          # more forward (-Y) uphill
    su = gait.make_walk(stairs="up")
    assert abs(su["walk"]["step_m"] - 0.29) < 1e-9 and su["walk"]["ground"]["grade"] > 0.5
    try:
        tr.make_transition("start", stairs="up")
        raise AssertionError("transitions on stairs should be refused")
    except ValueError:
        pass
    try:
        gait.make_walk(gait="jog", slope=5)
        raise AssertionError("running on a slope should be refused")
    except ValueError:
        pass


def test_024_foot_slope_spring():
    """0.24: with the rig's foot given, the toe joint stays planted at push-off (jog too);
    start, stop and turn work on slopes and join the slope walk; stances spring in the legs."""
    import math, json
    from core import gait, transitions as tr
    foot = (0.151, 0.088, 0.044)            # the test rigs' foot over k0 0.958
    bf, ah, th = foot
    for g in ("walk", "brisk", "jog"):
        d = gait.make_walk(gait=g, in_place=False, cycles=2, foot=foot)
        assert d["walk"]["foot"] == list(foot)
        ks = d["keys"]
        for s in "LR":
            for a, b in d["contacts"]["foot_" + s]:
                if b - a < 3:
                    continue
                toes = []
                for f in range(a, b + 1):
                    k = ks[f - 1]
                    w, x, y, z = k["q"]["foot_" + s]
                    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
                    toes.append(np.array(k["p"]["foot_" + s]) + R @ np.array([0.0, -bf, th - ah]))
                toes = np.array(toes)
                low = toes[toes[:, 2] < toes[:, 2].min() + 0.01]
                assert np.ptp(low[:, :2], axis=0).max() < 0.008, (g, s, a, b)
    # no foot: the 0.23 output
    assert json.dumps(gait.make_walk(gait="jog")) == json.dumps(gait.make_walk(gait="jog", foot=None))
    # transitions on slopes join the slope walk at its first frame
    def rel(k):
        h = np.array(k["p"]["hips"])
        return {n: np.array(x) - h for n, x in k["p"].items()}, h[2]
    for kind, ang, sl in (("start", 0, 12), ("start", 0, -12), ("stop", 0, 12), ("stop", 0, -12),
                          ("turn", 180, 12), ("turn", 90, 12), ("turn", -90, -8)):
        d = tr.make_transition(kind, angle=ang, slope=sl)
        gr = d["transition"]["ground"]
        assert abs(gr["grade"] - math.tan(math.radians(sl))) < 1e-3
        ks = d["keys"]
        js = {"start": [len(ks) - 1], "stop": [0], "turn": [0, len(ks) - 1]}[kind]
        for j in js:
            sl_j = gr["end_slope_deg"] if (kind == "turn" and j > 0) else sl
            rw, zw = rel(gait.make_walk(slope=sl_j)["keys"][0])
            r, z = rel(ks[j])
            assert abs(z - zw) < 1e-3, (kind, sl, j)
            # a quarter turn on a slope ends in the level walk with its feet on the slope
            lim = 0.03 if (kind == "turn" and j > 0 and sl_j != sl and abs(sl_j) < 1) else 0.008
            assert max(np.linalg.norm(r[n] - rw[n]) for n in rw) < lim, (kind, ang, sl, j)
        # stance feet on the slope (the sole point SOLE over the plane), legs within reach
        for s in "LR":
            for a, b in d["contacts"]["foot_" + s]:
                hs = []
                for f in range(a, b + 1):
                    x, y, yaw = d["root"][f - 1]
                    c, s_ = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
                    p = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]) @ np.array(ks[f - 1]["p"]["foot_" + s])
                    p = p + np.array([x, y, -gr["grade"] * y])
                    hs.append(p[2] + gr["grade"] * p[1])
                if b - a >= 8:              # (short ones: a push-off already under way)
                    assert abs(min(hs) - gait.SOLE) < 0.006, (kind, sl, s, a, min(hs))
        for k in ks:
            for s in "LR":
                assert np.linalg.norm(np.array(k["p"]["foot_" + s]) - np.array(k["p"]["hips"])) < 0.98
    # stances: the legs work, the loop still closes, the feet stay put
    P = json.load(open(os.path.join(os.path.dirname(__file__), "..", "cascadeur_lite", "examples", "poses_legionary.json")))
    pz = P["poses"]["guard"]
    for style, kw in (("ease", {}), ("guard", {"pose": pz}), ("ease", {"load": "march", "exertion": 1.0})):
        d0 = gait.make_breath(style, spring=0, **kw)
        d1 = gait.make_breath(style, **kw)
        assert d1["breath"]["spring"]["amount"] == 1.0 and "spring" not in d0["breath"]
        h0 = np.array([k["p"]["hips"] for k in d0["keys"]])
        h1 = np.array([k["p"]["hips"] for k in d1["keys"]])
        assert np.allclose(h1[0], h1[-1])
        assert np.ptp(h1[:, 2]) > np.ptp(h0[:, 2]) + 0.003
        assert max(np.ptp(h1[:, 0]), np.ptp(h1[:, 1])) > 0.018
        for s in "LR":
            fs = np.array([k["p"]["foot_" + s] for k in d1["keys"]])
            assert np.ptp(fs, axis=0).max() < 1e-9


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)


def test_025_roll_pelvis_arms():
    """0.25: walks carry "toe_roll" (the toes bend at push-off on the rig) and a steeper heel
    strike; the pelvis rises and falls 3+ cm and lists 4+ degrees each way; on the rig's foot,
    the heel rocker turns about the heel (both ways meet at a flat foot); stances with spring
    move the shoulders and hands with the chest (no shrug of their own)."""
    import json, math
    from core import gait, transitions as tr
    foot = (0.151, 0.088, 0.044)
    d = gait.make_walk(foot=foot)
    assert d["toe_roll"] is True
    assert tr.make_transition("stop", foot=foot)["toe_roll"] is True
    z = [k["p"]["hips"][2] for k in d["keys"]]
    assert max(z) - min(z) > 0.03
    # heel strike: the foot's toe up about 20 degrees at the first frame
    w, x, y, zq = d["keys"][0]["q"]["foot_L"]
    fz = 2 * (y * zq + x * w) * -1.0        # z of R @ (0, -1, 0)
    assert math.degrees(math.asin(fz)) > 17.0
    # pelvis list from the hips quaternion: roll about the forward axis
    rolls = []
    for k in d["keys"]:
        w, x, y, zq = k["q"]["hips"]
        xz = 2 * (x * zq - y * w)           # z of R @ (1, 0, 0)
        rolls.append(math.degrees(math.asin(xz)))
    assert max(rolls) > 4.0 and min(rolls) < -4.0
    # rig foot: continuous at a flat foot, heel pivot for toes up on level ground
    rf = gait._rig_foot(foot)
    p = np.array([0.0, 0.0, gait.SOLE])
    a0 = rf(p, np.eye(3))
    assert np.allclose(a0, rf(p, gait._rx(1e-4)), atol=1e-5) and np.allclose(a0, rf(p, gait._rx(-1e-4)), atol=1e-5)
    piv = p + gait.HEEL
    Rt = gait._rx(-20.0)                     # toes up
    a1 = rf(piv + Rt @ (-gait.HEEL), Rt)
    assert abs(np.linalg.norm(a1 - piv) - np.linalg.norm(a0 - piv)) < 1e-9   # turned about the heel
    # stances: shoulders and hands ride with the chest
    root = os.path.join(os.path.dirname(__file__), "..")
    P = json.load(open(os.path.join(root, "cascadeur_lite", "examples", "poses_legionary.json")))
    for style, kw in (("ease", {}), ("guard", {"pose": P["poses"]["guard"]})):
        b = gait.make_breath(style, **kw)
        for part in ("shoulder_L", "shoulder_R", "hand_L", "hand_R"):
            dist = [np.linalg.norm(np.subtract(k["p"][part], k["p"]["chest"])) for k in b["keys"]]
            assert max(dist) - min(dist) < 0.004, (style, part, max(dist) - min(dist))
        b0 = gait.make_breath(style, spring=0.0, **kw)   # spring off: the 0.23 stance
        sh = [np.linalg.norm(np.subtract(k["p"]["shoulder_L"], k["p"]["chest"])) for k in b0["keys"]]
        assert max(sh) - min(sh) > 0.004


def test_026_straight_standing_leg():
    """0.26: walking, the standing leg nearly straightens at mid-stance (no crouched walk):
    the hips point is level with the hip joints (rig hip_drop 0, so a rig with a higher pelvis
    bone is raised on import) and the pelvis goes up to 0.991 of the leg."""
    from core import gait, transitions as tr
    sp = gait._speed_params(None, "walk", 0.62, 1.1)
    assert sp["reach"] == gait.WALK_REACH and gait.WALK_REACH > 0.99
    assert gait._speed_params(None, "jog", 0.62, 1.1)["reach"] == gait.REACH
    d = gait.make_walk()
    z = [k["p"]["hips"][2] for k in d["keys"]]
    assert d["rig"]["hip_drop"] == 0.0
    assert max(z) > 0.97 and max(z) - min(z) > 0.025, (min(z), max(z))
    assert gait.make_walk(gait="jog")["rig"]["hip_drop"] == 0.0
    assert gait.make_walk(stairs="up")["rig"]["hip_drop"] == 0.0          # 0.28: stairs too
    assert tr.make_transition("stop")["rig"]["hip_drop"] == 0.0


def test_027_arms_back_head_nod():
    """0.27: walking, the hand swings well behind the trunk (the upper arm further back than
    forward, checked on a rig in blender_027); the doc names the
    neutral chest/head offsets ("spine_rest") so the rig keeps its own spine curve; the face
    nods and rolls a little with the step instead of staying locked."""
    import numpy as np
    from core import gait, transitions as tr
    d = gait.make_walk()
    assert d["spine_rest"]["chest"] == [float(x) for x in gait.CHEST_OFF]
    assert tr.make_transition("start")["spine_rest"] == d["spine_rest"]
    assert d["arm_bend_min"] >= 10 and tr.make_transition("stop")["arm_bend_min"] == d["arm_bend_min"]
    assert gait.CHEST_YAW_DEG >= 7.0           # the chest turns against the pelvis (was 4.5)
    ang = []
    for k in d["keys"]:
        v = np.array(k["p"]["hand_L"]) - np.array(k["p"]["shoulder_L"])
        ang.append(np.degrees(np.arctan2(-v[1], -v[2])))
    assert min(ang) < -18 and 8 < max(ang) < 35, (min(ang), max(ang))   # hand line; the upper arm: blender_027
    fz = [k["orient"]["head"]["fwd"][2] for k in d["keys"]]
    ux = [k["orient"]["head"]["up"][0] for k in d["keys"]]
    assert 0.01 < max(fz) - min(fz) < 0.06 and max(ux) - min(ux) > 0.01, (fz, ux)


def test_028_stances_strikes_live():
    """0.28: stances and strikes put the hips point at the hip joints (rig hip_drop 0) and keep
    the rig's spine curve (spine_rest); a guard keeps a crouch of its own; the liveliness
    sliders (core/live.py) scale the motion and are written into the doc."""
    import json
    import numpy as np
    import pytest
    from core import gait, strikes, stance, live, transitions as tr
    lib = json.load(open(os.path.join(os.path.dirname(__file__), "..", "cascadeur_lite", "examples",
                                      "poses_legionary.json")))
    guard = lib["poses"]["guard"]
    docs = [gait.make_breath("ease"), gait.make_breath("guard", pose=guard),
            stance.idle_doc(guard), strikes.make_strike("thrust"), strikes.make_strike("cut")]
    for d in docs:
        assert d["rig"]["hip_drop"] == 0.0 and d["spine_rest"]["chest"], d["name"] if "name" in d else d
    assert stance.GUARD_CROUCH > 0.01
    assert stance.plant(guard, crouch=0.02)["_drop"] - stance.plant(guard)["_drop"] == pytest.approx(0.02, abs=1e-4)
    # sliders
    assert live.parse(None) == {p: 1.0 for p in live.PARTS}
    assert live.parse({"all": 2.0, "arms": 0.5})["arms"] == 1.0
    with pytest.raises(ValueError):
        live.parse({"legs": 1.0})
    assert "live" not in gait.make_walk()

    def hand_span(d, s="hand_R"):
        h = np.array([k["p"][s] for k in d["keys"]])
        return float(np.ptp(h, axis=0).max())

    def yaw_span(d):
        return float(np.ptp([np.degrees(2 * np.arctan2(k["q"]["chest"][3], k["q"]["chest"][0]))
                             for k in d["keys"]]))
    w0, w1 = gait.make_walk(), gait.make_walk(live={"arms": 1.6, "trunk": 2.0})
    assert w1["live"]["trunk"] == 2.0
    assert hand_span(w1) > hand_span(w0) * 1.15 and yaw_span(w1) > yaw_span(w0) * 1.8
    w2 = gait.make_walk(live=0.0)
    assert yaw_span(w2) < 0.1
    assert tr.make_transition("start", live=1.4)["live"]["head"] == 1.4
    b0, b1 = gait.make_breath("guard", pose=guard), gait.make_breath("guard", pose=guard, live={"arms": 2.0})
    assert hand_span(b1) > hand_span(b0) * 1.8
    s0, s1 = strikes.make_strike("cut"), strikes.make_strike("cut", live={"trunk": 1.5})
    assert yaw_span(s1) > yaw_span(s0) * 1.3


def test_lead_in_from_stance():
    # 0.30: a strike started from the living stance: the idle comes first, the strike's
    # phases and impact event move with it, no pose jump at the join
    from core import animjson as aj, stance, strikes
    import numpy as np, os
    lib = aj.load(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "cascadeur_lite/examples/poses_legionary.json"))
    b = strikes.make_strike("cut")
    d, info = stance.lead_in(b, lib["poses"]["guard"], frames=30)
    assert aj.validate(d) == []
    sh = info["shift"]
    assert sh >= 20
    assert d["phases"]["contact"] == b["phases"]["contact"] + sh
    assert int(d["events"][0]["frame"]) == int(b["events"][0]["frame"]) + sh
    assert d["events"][0]["kind"] == "slash"
    dn = aj.evaluate(d)
    hips = np.asarray(dn["p"]["hips"])
    jumps = np.linalg.norm(np.diff(hips, axis=0), axis=1)
    fl = list(dn["frames"])
    seam = [j for f, j in zip(fl[1:], jumps) if 20 <= f <= sh + 6]
    assert max(seam) < 0.03, max(seam)            # no pop at the seam (the lunge comes later)
    assert "props" not in b or d.get("props") == b.get("props")


def test_strike_step_on_windup():
    """0.31: step="windup" plants the front foot before the strike fires."""
    from core import strikes, animjson as aj
    for kind in ("cut", "thrust"):
        d = strikes.make_strike(kind, step="windup")
        dn = aj.evaluate(d)
        fr = list(dn["frames"])
        C = d["phases"]["contact"]
        fy = np.array(dn["p"]["foot_L"])[:, 1]
        moving = [fr[i] for i in range(1, len(fy)) if abs(fy[i] - fy[i - 1]) > 1e-4 and fr[i] <= C]
        assert moving and moving[-1] <= C - 5, (kind, moving[-1:], C)
        v = np.linalg.norm(np.diff(np.array(dn["p"]["hand_R"]), axis=0), axis=1) * d["fps"]
        assert abs(fr[1 + int(np.argmax(v))] - C) <= 2
        base = strikes.make_strike(kind)
        db = aj.evaluate(base)
        # same lunge either way
        assert abs(np.array(db["p"]["foot_L"])[-1, 1] - fy[-1]) < 1e-3
    import pytest
    with pytest.raises(ValueError):
        strikes.make_strike("cut", step="hop")


def test_windup_from_stance_single_step():
    """0.31: from the stance, a wind-up step keeps the rear foot: one step only."""
    from core import strikes, stance, animjson as aj
    lib = aj.load(os.path.join(os.path.dirname(__file__), "..", "cascadeur_lite", "examples", "poses_legionary.json"))
    b = strikes.make_strike("cut", step="windup")
    d, info = stance.lead_in(b, lib["poses"]["guard"], frames=30, keep_rear=True)
    assert info["steps"] == []
    dn = aj.evaluate(d)
    fr = list(dn["frames"])
    fl = np.array(dn["p"]["foot_L"]); frr = np.array(dn["p"]["foot_R"])
    mvL = {fr[i] for i in range(1, len(fr)) if np.linalg.norm(fl[i] - fl[i - 1]) > 1e-4}
    mvR = {fr[i] for i in range(1, len(fr)) if np.linalg.norm(frr[i] - frr[i - 1]) > 1e-4}
    C = d["phases"]["contact"]
    assert not (mvL & mvR & set(range(1, C + 1)))   # never both feet moving before the hit


def test_034_defense_moves_join_the_guard():
    """0.34: blocks, parries, hit reactions, steps and turns start on combat_idle's first
    frame (same pose and seed) and end on it in place; steps and turns carry the root."""
    from core import defense, stance, animjson as aj
    lib = aj.load(os.path.join(os.path.dirname(__file__), "..", "cascadeur_lite", "examples", "poses_legionary.json"))
    pz = lib["poses"]["guard"]
    idle = stance.idle_doc(pz, 1, 60, 30, (0, 0, 0), 0.0, leg_length=0.9, name="i", seed=0)["keys"][0]
    clips = defense.all_clips(30)
    assert len(clips) == 17
    for nm, d in clips.items():
        a, b = d["keys"][0], d["keys"][-1]
        assert "head" not in a["p"]
        for r, v in idle["p"].items():
            assert np.linalg.norm(np.array(a["p"][r]) - v) < 1e-4, (nm, r)
            assert np.linalg.norm(np.array(b["p"][r]) - v) < 1e-3, (nm, r)
        for r, v in idle["pole"].items():
            assert np.linalg.norm(np.array(a["pole"][r]) - v) < 1e-4, (nm, r)
        for k in d["keys"]:
            assert k["p"]["foot_L"][2] >= 0.039 and k["p"]["foot_R"][2] >= 0.039, nm
        kind = nm.split("_")[0]
        if kind in ("block", "parry", "hit"):
            assert d["events"] and d["events"][0]["type"] == kind, nm
    assert clips["step_left"]["root_end"][:2] == [0.32, 0.0]
    assert clips["step_back"]["root_end"][:2] == [0.0, 0.32]
    assert abs(clips["turn_left"]["root_end"][2] - 90) < 1e-6
    assert any(k.get("q") for k in clips["turn_right"]["keys"])


def test_035_lively_moves_and_variants():
    """0.35: the moves are livelier (weight, breath, follow-through) and come in variants with
    their own pace, delay and reach; every one still starts and ends on the guard."""
    from core import defense, stance, animjson as aj
    lib = aj.load(os.path.join(os.path.dirname(__file__), "..", "cascadeur_lite", "examples", "poses_legionary.json"))
    pz = lib["poses"]["guard"]
    idle = stance.idle_doc(pz, 1, 60, 30, (0, 0, 0), 0.0, leg_length=0.9, name="i", seed=0)["keys"][0]
    clips = defense.all_clips(30, variants=(0, 1, 2))
    assert len(clips) == 51
    for nm, d in clips.items():
        a, b = d["keys"][0], d["keys"][-1]
        for r, v in idle["p"].items():
            assert np.linalg.norm(np.array(a["p"][r]) - v) < 1e-4, (nm, r)
            assert np.linalg.norm(np.array(b["p"][r]) - v) < 2e-3, (nm, r)
    # the variants differ in length and timing, steps keep their distance, turns their angle
    lens = {len(clips[f"block_front{s}"]["keys"]) for s in ("", "_v1", "_v2")}
    assert len(lens) > 1
    assert clips["step_left_v2"]["root_end"][:2] == [0.32, 0.0]
    assert abs(clips["turn_right_v1"]["root_end"][2] + 90) < 1e-6
    ev = [clips[f"hit_front{s}"]["events"][0]["frame"] for s in ("", "_v1", "_v2")]
    assert len(set(ev)) > 1
    # live=0: no weight, breath or lag on top of the move; the default adds some
    still = defense.make("step", "left", live=0)
    lively = defense.make("step", "left")
    dh = max(np.linalg.norm(np.subtract(x["p"]["hips"], y["p"]["hips"])) for x, y in zip(still["keys"], lively["keys"]))
    assert 0.015 < dh < 0.06
    assert lively.get("live") is None and defense.make("block", "front", live=1.5)["live"]["pelvis"] == 1.5
    assert clips["block_high_v1"]["variant"]["n"] == 1 and clips["block_high_v1"]["name"] == "block_high_v1"
