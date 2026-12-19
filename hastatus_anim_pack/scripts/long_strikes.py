"""Cascadeur Lite 0.56 (Vladimir's spec 053, their 0.53b): the strikes long again, ~2.0 s, contact ~1.0 s.

The game plays strikes at native speed and takes the contact from the clip, so a longer clip is a
slower blow. Every strike of both packs (the thrusts, slashes, the overhead `slash`, the combo
variants, bash, the culture cuts, thrusts and shield blows, the tired thrust and bash) is re-timed
from its finished clip, its poses untouched:

  guard -> cocked    ~0.5 s   the wind-up, slowed (the hand drawn back to its farthest point)
  cocked -> strike   ~0.3 s   a settle, slower still: the man measures the blow
  the blow           as fast as before: the last 4-6 frames before the contact and 3 after it
                     play frame for frame at the clip's own speed, so the point still snaps in
                     (thrust_parried: the 6 frames of the parry too, so the exchange stays in step)
  return             ~0.9 s   follow-through eased back to the base pose

One monotone cubic time curve (no step or stop in it) maps each new frame to a time of the old clip;
the feet go straight between their places (build_hastatus_fatigue.sample), the first and last frames
are the old ones, so the base-pose ends and the 0.55 head stay. Events (contact with its target and
hitstop, parry, guard ...) and extras.release move with the curve. Tired clips keep their 0.51 ratios
(wind-up +10 % x f, recovery +50 % x f): thrust_b_tired100 2.6 s, contact 1.1 s.

parry_counter (the defender's rim parry, then the counter) keeps its timing up to the counter's
contact (0.97 s) and gets the long return. The exchanges thrust_board and parry_counter are re-synced
on the new clocks and re-checked (build_hastatus_exchanges.exchange); bash_stab stays FAILED.

Each clip goes through check_clip as a strike (1.8-2.2 s, contact 0.3-1.6 s) and against its 1.0 s
self with the same arguments: no fail the old clip did not have. Report: previews/long_strikes_056.json,
and long_strikes_056 in each clip's *_check.json.

    python hastatus_anim_pack/scripts/long_strikes.py [--clips thrust,gaul/cut_over] [--no-exchanges] [--final]
Run once on the 0.55 clips (a second run sees 2 s clips and skips them).
"""
import os
import sys
import json
import re
import shutil
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "cultures_anim_pack", "scripts"))
import build_hastatus_relaxed as R  # noqa: E402
import build_hastatus_charge as C  # noqa: E402
import build_hastatus_fatigue as F  # noqa: E402
from build_hastatus_relaxed import B, G, gp, copy_loc  # noqa: E402
import culture_kit as K  # noqa: E402

FPS = 30
HC = os.path.join(REPO, "hastatus_anim_pack", "clips_glb")
CC = os.path.join(REPO, "cultures_anim_pack", "clips_glb")
HPREV = os.path.join(REPO, "hastatus_anim_pack", "previews")
CPREV = os.path.join(REPO, "cultures_anim_pack", "previews")

ROMAN = ["thrust", "thrust_b", "thrust_c", "slash", "slash_short_a", "slash_short_b", "stab_close",
         "thrust_parried", "bash", "thrust_b_tired50", "thrust_b_tired100", "bash_tired50", "bash_tired100",
         "parry_counter"]
CULTURE = ["archer/slash", "archer/thrust", "gaul/cut_fore", "gaul/cut_over", "gaul/shield_bash",
           "hoplite/shield_push", "hoplite/thrust_over", "hoplite/thrust_under", "iberian/chop",
           "iberian/shield_bash", "iberian/thrust", "libyan/shield_push", "libyan/thrust_a", "libyan/thrust_b",
           "slinger/slash", "slinger/thrust"]
CONTACT_S, TOTAL_S = 1.0, 2.0
COCK = 0.5               # share of the time to the contact spent drawing back
FOLLOW = 3               # frames after the contact at the clip's own speed
PARRIED = 14             # thrust_parried: the rim meets the blade (build_hastatus_strikes.PARRIED)


# --------------------------------------------------------------------------- the time curve
def pchip(xk, yk):
    """Monotone cubic (Fritsch-Carlson) through (xk, yk); returns f(x) for arrays."""
    xk, yk = np.asarray(xk, float), np.asarray(yk, float)
    h = np.diff(xk)
    d = np.diff(yk) / h
    m = np.zeros_like(yk)
    for i in range(1, len(xk) - 1):
        if d[i - 1] * d[i] <= 0:
            m[i] = 0.0
        else:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    m[0], m[-1] = d[0], d[-1]

    def f(x):
        x = np.atleast_1d(np.asarray(x, float))
        i = np.clip(np.searchsorted(xk, x, side="right") - 1, 0, len(h) - 1)
        t = (x - xk[i]) / h[i]
        h00, h10 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t
        h01, h11 = -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
        return h00 * yk[i] + h10 * h[i] * m[i] + h01 * yk[i + 1] + h11 * h[i] * m[i + 1]
    return f


def hand_of(name, ex):
    c = (ex.get("events") or {}).get("contact") or {}
    if isinstance(c, dict) and c.get("point") == "hand_L":
        return "LeftHand_d"
    return "LeftHand_d" if re.search(r"bash|push", name) else "RightHand_d"


def cocked(frames, c, hand):
    """The frame of the wind-up where the striking hand is farthest back along the blow."""
    P = np.array([G(L)[B.names[hand]][:3, 3] for L in frames[:c + 1]])
    d = P[c] - P[0]
    if np.linalg.norm(d) < 1e-3:
        return int(round(0.5 * c))
    proj = (P - P[0]) @ (d / np.linalg.norm(d))
    lo, hi = 2, max(3, c - 3)
    k = lo + int(np.argmin(proj[lo:hi]))
    return k if proj[k] < -0.01 else int(round(0.5 * c))


def keys_for(name, frames, c, ex):
    n = len(frames)
    f = float(ex.get("fatigue") or 0.0)
    tc = int(round(FPS * CONTACT_S * (1 + F.WINDUP * f)))
    te = tc + int(round(FPS * (TOTAL_S - CONTACT_S) * (1 + F.RECOVERY * f)))
    if name == "parry_counter":          # the parry and the counter as they are, the return long
        return [(k, k) for k in range(c + 3)] + [(te, n - 1)], None
    p = cocked(frames, c, hand_of(name, ex))
    s0 = max(p + 2, c - 5)
    if name == "thrust_parried":         # the parry on the blade plays at its own speed
        s0 = PARRIED - 6             # (build_hastatus_exchanges.PARRY: the rim sweeps in over 6 frames)
    s0 = min(s0, c - 2)
    S = c - s0
    tp = int(round(COCK * tc))
    xk, yk = [0], [0]
    if 0 < p < s0 - 1 and tp < tc - S - 1:
        xk.append(tp)
        yk.append(p)
    fo = min(FOLLOW, n - 2 - c)
    for k in range(-S, fo + 1):           # a knot on every frame of the blow: it plays at its own speed
        xk.append(tc + k)
        yk.append(c + k)
    xk.append(te)
    yk.append(n - 1)
    return [(int(a), int(b)) for a, b in zip(xk, yk)], p


def retime(frames, keys, snap=()):
    xk, yk = zip(*keys)
    f = pchip(xk, yk)
    N = int(xk[-1]) + 1
    u = f(np.arange(N))
    u[0], u[-1] = 0.0, len(frames) - 1.0
    for k in snap:                  # frames where a prop went into the body between two old frames
        u[k] = float(round(u[k]))
    assert np.all(np.diff(u) > -1e-9), "time curve not monotone"
    out = [F.sample(frames, float(x)) for x in u]
    out[0], out[-1] = copy_loc(frames[0]), copy_loc(frames[-1])
    # a frame between two old ones whose sole dips under the old clip's lowest (a toe turning over,
    # bash frame 28) plays the nearer old frame instead
    low_src = min(_sole(L) for L in frames)
    for k in range(1, N - 1):
        if abs(u[k] - round(u[k])) > 1e-6 and _sole(out[k]) < low_src - 0.0005:
            u[k] = float(round(u[k]))
            out[k] = copy_loc(frames[int(u[k])])
    return out, u


_FEET = None


def _sole(L):
    global _FEET
    if _FEET is None:
        _FEET = gp._foot_mask(B)
    return float(B.skin(G(L))[_FEET][:, 1].min())


def new_frame(u, src):
    """The new frame where the old clip's frame src plays."""
    return int(round(float(np.interp(src, u, np.arange(len(u))))))


# --------------------------------------------------------------------------- checks
def models(ex, culture):
    out = {}
    for k, v in (ex.get("props") or {}).items():
        if v is None:
            continue
        if culture == "roman":
            if k == "gladius":
                out[k] = C.GLADIUS_GLB
            elif k == "scutum":
                out[k] = C.SCUTUM_GLB
        else:
            try:
                out[k] = K.prop_glb(k)
            except KeyError:
                pass
    return out


def check(path, name, kind, ex, culture, extra=None):
    acc = {"culture": culture, "frontage": ex.get("frontage_m") or C.FRONTAGE}
    acc.update(extra or {})
    try:
        return gp.check_clip(path, R.BODY_GLB, kind, props=models(ex, culture), accept=acc, step=1)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "fails": ["ERR " + repr(e)[:200]]}


def norm(f):
    return re.sub(r"[-\d.]+", "#", f)


# --------------------------------------------------------------------------- one clip
def do_clip(spec):
    culture, name = ("roman", spec) if "/" not in spec else spec.split("/")
    src = os.path.join(HC, f"{name}.glb") if culture == "roman" else os.path.join(CC, culture, f"{name}.glb")
    j, _ = gp.read_glb(src)
    an = j["animations"][0]
    ex = dict(an.get("extras") or {})
    prefix, clip_id = an["name"].split("/", 1)
    if float(ex["seconds"]) >= 1.8:
        return {"clip": spec, "skipped": f"already {ex['seconds']} s"}
    frames, _c = R._clip_locals(src)
    ev = ex.get("events") or {}
    c = int(ev["contact"]["frame"])
    keys, p = keys_for(name, frames, c, ex)
    tmp = tempfile.mkdtemp(prefix="ls056_")
    old_copy = os.path.join(tmp, "old.glb")
    shutil.copy(src, old_copy)
    out = os.path.join(tmp, "new.glb")
    d_old = check(old_copy, name, "once", ex, culture)
    old_n = {norm(x) for x in d_old["fails"]}
    snap = set()
    for _try in range(3):
        rep = _build(spec, src, name, culture, ex, prefix, clip_id, frames, keys, p, snap, out, d_old, old_n)
        hits = rep.pop("_hits")
        if rep["ok"] or not hits or hits <= snap:
            break
        snap |= hits
    ok = rep["ok"]
    if ok:
        shutil.copy(out, src)
    else:
        shutil.copy(out, src[:-4] + ".056.FAILED.glb")
    shutil.rmtree(tmp, ignore_errors=True)
    a_new = rep.pop("_a_new")
    cj = (os.path.join(HPREV, f"{name}_check.json") if culture == "roman"
          else os.path.join(CPREV, culture, f"{name}_check.json"))
    if os.path.exists(cj):
        with open(cj, encoding="utf-8") as fh:
            J = json.load(fh)
        J["long_strikes_056"] = {"check_version": gp.CHECK_VERSION, **rep,
                                 "strike_check": {k: a_new.get(k) for k in ("ok", "fails", "contact_s",
                                                                            "base_pose", "head_yaw_deg")}}
        with open(cj, "w", encoding="utf-8") as fh:
            json.dump(J, fh, indent=1, default=str)
    print("CLIP", spec, "OK" if ok else "FAIL", rep["seconds"], rep["contact_s"], rep["timing_fails"],
          rep["new_fails_vs_055"], flush=True)
    return rep


def _build(spec, src, name, culture, ex, prefix, clip_id, frames, keys, p, snap, out, d_old, old_n):
    ev = ex.get("events") or {}
    new, u = retime(frames, keys, snap)
    N = len(new)
    ev2 = {}
    for k, v in ev.items():
        if isinstance(v, dict) and "frame" in v:
            fr = N - 1 if int(v["frame"]) >= len(frames) - 1 else new_frame(u, v["frame"])
            ev2[k] = {**v, "frame": fr, "time_s": round(fr / FPS, 4)}
        else:
            ev2[k] = v
    rel = ex.get("release")
    rel2 = None if rel is None else round(new_frame(u, float(rel) * (len(frames) - 1)) / (N - 1), 4)
    seconds = (N - 1) / FPS
    old_s = ex["seconds"]
    ex2 = {k: v for k, v in ex.items() if k not in ("seconds", "once", "move", "release", "label", "fps")}
    ex2["events"] = ev2
    ex2["retimed_056"] = {"from_seconds": old_s, "keys_new_to_old_frame": [[int(a), int(b)] for a, b in keys],
                          "cocked_old_frame": p,
                          "note": "their spec 053 / 0.53b: ~2 s strike, contact ~1 s; poses of the 0.55 clip"}
    if snap:
        ex2["retimed_056"]["frames_on_old_frames"] = sorted(snap)
    gp.write_clip(R.TEMPLATE, out, new, B, name=clip_id)
    gp.set_meta(out, out, clip_id, seconds, True, move=ex.get("move") or 0.0, release=rel2,
                label=ex.get("label") or "", prefix=prefix, extra=ex2)
    # the check: as a strike now, and against the old clip with the same arguments
    f = float(ex.get("fatigue") or 0.0)
    kind = "once" if name == "parry_counter" else "strike"
    acc_extra = {}
    if f:
        acc_extra = {"strike_s": (1.8, 2.2 * (1 + 0.25 * f)), "release": (0.38, 0.55)}
    a_new = check(out, name, kind, ex2, culture, acc_extra)
    d_new = check(out, name, "once", ex2, culture)
    newf = [x for x in d_new["fails"] if norm(x) not in old_n]
    time_f = [x for x in a_new["fails"] if x.startswith(("strike ", "contact at"))]
    rep = {"clip": spec, "seconds": [old_s, round(seconds, 4)],
           "contact_s": [ev["contact"].get("time_s"), ev2["contact"]["time_s"]],
           "release": [rel, rel2], "keys": keys, "cocked": p,
           "timing_fails": time_f, "new_fails_vs_055": newf,
           "old_fails": d_old["fails"], "lint_warnings": [(d_old.get("lint_proxy") or {}).get("warnings"),
                                                         (d_new.get("lint_proxy") or {}).get("warnings")],
           "head_yaw_deg": a_new.get("head_yaw_deg")}
    rep["ok"] = not time_f and not newf
    hits = set()
    for k, v in d_new.items():
        if k.endswith("_in_body_at") and v:
            hits |= {int(fr) for fr, *_ in v}
    rep["_hits"] = {h for h in hits if 0 < h < N - 1}
    rep["_a_new"] = a_new
    return rep


# --------------------------------------------------------------------------- the pack's own check
def final_check(spec):
    """The strike as the builders check it: the guard's own reach sideways (clear) and, for the
    cultures, the start/end on the culture's guard.glb."""
    culture, name = ("roman", spec) if "/" not in spec else spec.split("/")
    path = os.path.join(HC, f"{name}.glb") if culture == "roman" else os.path.join(CC, culture, f"{name}.glb")
    ex = gp.Clip(path, B).extras
    if culture == "roman":
        clear, guard = C.guard_clear(), None
    else:
        items = [k for k, v in (ex.get("props") or {}).items() if v is not None]
        clear, guard = K.guard_clear(culture, items), os.path.join(CC, culture, "guard.glb")
    f = float(ex.get("fatigue") or 0.0)
    extra = {"clear": clear}
    if f:
        extra.update({"strike_s": (1.8, 2.2 * (1 + 0.25 * f)), "release": (0.38, 0.55)})
    acc = {"culture": culture, "frontage": ex.get("frontage_m") or C.FRONTAGE, **extra}
    kind = "once" if name == "parry_counter" else "strike"
    r = gp.check_clip(path, R.BODY_GLB, kind, props=models(ex, culture), guard_glb=guard, step=1, accept=acc)
    cj = (os.path.join(HPREV, f"{name}_check.json") if culture == "roman"
          else os.path.join(CPREV, culture, f"{name}_check.json"))
    with open(cj, encoding="utf-8") as fh:
        J = json.load(fh)
    J["long_strikes_056"]["strike_check"] = {k: r.get(k) for k in ("ok", "fails", "contact_s", "lateral_m",
                                                                    "base_pose", "head_yaw_deg", "lint_proxy")}
    with open(cj, "w", encoding="utf-8") as fh:
        json.dump(J, fh, indent=1, default=str)
    print("FINAL", spec, "OK" if r["ok"] else "FAIL", r["fails"], flush=True)
    return {"clip": spec, "ok": r["ok"], "fails": r["fails"]}


# --------------------------------------------------------------------------- the exchanges
def exchanges():
    import build_hastatus_exchanges as X
    import build_hastatus_hits as H

    def ev(name):
        return gp.Clip(os.path.join(HC, f"{name}.glb"), B).extras["events"]
    ct = ev("thrust")["contact"]["frame"]
    tp = gp.Clip(os.path.join(HC, "thrust_parried.glb"), B)
    keys = tp.extras["retimed_056"]["keys_new_to_old_frame"]
    xk, yk = zip(*keys)
    u = pchip(xk, yk)(np.arange(int(xk[-1]) + 1))
    rim = new_frame(u, PARRIED)
    pc = ev("parry_counter")
    d0 = rim - int(pc["parry"]["frame"])
    counter = d0 + int(pc["contact"]["frame"])
    X.EX["thrust_board"].update(
        att=[("thrust", 0)], dfn=[("hit_shield_light", ct - H.HIT)], place=("board", ct, H.HIT),
        contacts={"attacker_point_on_board": ct})
    X.EX["parry_counter"].update(
        att=[("thrust_parried", 0), ("hit_torso_light", counter - H.HIT)], dfn=[("parry_counter", d0)],
        place=("stab_def", counter, int(pc["contact"]["frame"])),
        contacts={"rim_on_blade": rim, "counter": counter})
    return {nm: {k: v for k, v in X.exchange(nm).items() if k != "per_frame"} for nm in ("thrust_board", "parry_counter")}


if __name__ == "__main__":
    argv = sys.argv[1:]
    want = argv[argv.index("--clips") + 1].split(",") if "--clips" in argv else ROMAN + CULTURE
    if "--final" in argv:            # only the pack's check on the clips as they are
        print(json.dumps([final_check(s) for s in want]))
        raise SystemExit(0)
    reps = [do_clip(s) for s in want]
    out = {"clips": reps, "final": [final_check(s) for s in want]}
    if "--no-exchanges" not in argv and "--clips" not in argv:
        out["exchanges"] = exchanges()
    tag = argv[argv.index("--tag") + 1] if "--tag" in argv else "all"
    with open(os.path.join(HPREV, f"long_strikes_056{'' if tag == 'all' else '_' + tag}.json"), "w",
              encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=str)
    print("SUMMARY", sum(r.get("ok", True) for r in reps), "of", len(reps), "OK", flush=True)
