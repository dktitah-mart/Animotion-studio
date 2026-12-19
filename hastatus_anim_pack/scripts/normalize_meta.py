"""0.54 (their fix list, item 9): the same extras keys on every clip of both packs, as the 0.50 clips
carry them (gamepack.EXTRAS_KEYS), filled in place in the GLBs.

  thrust, slash, bash (0.44/0.45)   events.contact from the clip's release (and the target and
                                    hitstop of the authoring json), props gladius/scutum in hand
  impact, death                     events.hit from the release; a death's fall (hips 10 cm down)
                                    and ground (hips within 2 cm of their lowest) measured
  march_stop_draw                   its authoring json's events (halt, hilt hide, gladius show...)
  the rest                          missing keys filled: events {}, the pack's frontage, the state
                                    and props the clip plays in, base_pose where one applies (else null)

Writes previews/meta_keys.json (per clip: keys present, events) for both packs.

    python normalize_meta.py
"""
import os
import sys
import glob
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
from cascadeur_lite import gamepack as gp  # noqa: E402

HAST = os.path.join(ROOT, "hastatus_anim_pack")
CULT = os.path.join(ROOT, "cultures_anim_pack")
BODY = gp.Body(os.path.join(HAST, "game_body", "body.glb"))
IN_HAND = {"gladius": "RightHand", "scutum": "LeftHand"}
MARCH_PROPS = {"gladius": "sheathed", "scutum": "LeftHand", "pila": None}
STATE = {"guard": "3b combat", "run": "3b combat", "idle": "3b combat, idle in line",
         "thrust": "3b combat, strike", "slash": "3b combat, strike", "bash": "3b combat, strike",
         "impact": "3b combat, hit reaction", "death": "3b combat, death",
         "march_stop_draw": "march to 3b combat", "walk_march_inplace": "relaxed"}


LOOPS = {"walk_march_inplace"}
LABELS = {"walk_march_inplace": "March walk in place (legs source of march_walk)",
          "march_stop_draw": "March, halt, draw the gladius into the guard"}


def state_of(name):
    if name in STATE:
        return STATE[name]
    if name.startswith(("thrust", "slash", "stab")):
        return "3b combat, strike"
    if name == "draw_sword":
        return "relaxed to 3b combat"
    if name == "draw_sword_post_throw":
        return "3a pila to 3b combat"
    if name == "sheathe":
        return "3b combat to relaxed"
    if name.startswith("pila_"):
        return "3a pila"
    return None


def ev(frame, seconds, n, **more):
    e = {"frame": int(frame), "time_s": round(float(frame) / gp.FPS, 4)}
    e.update(more)
    return e


def hips_events(path, hit):
    c = gp.Clip(path, BODY)
    hy = np.array([BODY.globals(c, t)[BODY.names["Hips"]][1, 3] for t in c.times()])
    fall = next((k for k in range(hit, len(hy)) if hy[k] < hy[0] - 0.10), None)
    lo = float(hy.min())
    ground = next((k for k in range(len(hy)) if hy[k] < lo + 0.02), None)
    return fall, ground


def authoring_events(name):
    p = os.path.join(HAST, "clips_json", f"{name}.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p, encoding="utf-8")).get("events")


def fill(path, pack, culture_frontage):
    j, b = gp.read_glb(path)
    an = j["animations"][0]
    ex = an.setdefault("extras", {})
    name = os.path.basename(path)[:-4]
    if "seconds" not in ex:          # the two 0.36 clips were exported with no extras at all
        c = gp.Clip(path, BODY)
        h0 = BODY.globals(c, 0.0)[BODY.names["Hips"]][:3, 3]
        h1 = BODY.globals(c, c.seconds)[BODY.names["Hips"]][:3, 3]
        loop = name in LOOPS
        ex.update({"seconds": round(c.seconds, 4), "once": not loop,
                   "move": round(float(np.hypot(h1[0] - h0[0], h1[2] - h0[2])) / c.seconds, 3) if loop else 0.0,
                   "release": None, "label": LABELS.get(name, name), "fps": gp.FPS})
        if not loop:
            ex["move_end"] = round(float(np.hypot(h1[0] - h0[0], h1[2] - h0[2])), 3)
    n = int(round(ex["seconds"] * gp.FPS)) + 1
    before = dict(ex)
    ev_ = ex.get("events")
    if not isinstance(ev_, dict):
        ev_ = {}
    if pack == "hastatus" and name in ("thrust", "slash", "bash") and "contact" not in ev_:
        a = authoring_events(name) or [{}]
        a = a[0] if isinstance(a, list) and a else {}
        k = int(round(ex["release"] * (n - 1)))
        ev_["contact"] = ev(k, ex["seconds"], n, **{x: a[x] for x in ("target", "hitstop", "point") if x in a})
    if pack == "hastatus" and name in ("impact", "death") and "hit" not in ev_:
        k = int(round(ex["release"] * (n - 1)))
        ev_["hit"] = ev(k, ex["seconds"], n)
        if name == "death":
            fall, ground = hips_events(path, k)
            if fall is not None:
                ev_["fall"] = ev(fall, ex["seconds"], n)
            if ground is not None:
                ev_["ground"] = ev(ground, ex["seconds"], n)
    if pack == "hastatus" and name == "march_stop_draw" and not ev_:
        ev_ = dict(authoring_events(name) or {})
    ex["events"] = ev_
    if pack == "hastatus":
        ex.setdefault("frontage_m", 0.9)
        if ex.get("state") is None:
            ex["state"] = state_of(name)
        if ex.get("base_pose") is None and name.startswith(("march_walk_tired", "walk_march_inplace")):
            ex["base_pose"] = "march_carry"
        if ex.get("props") is None:
            if name in ("walk_march_inplace",):
                ex["props"] = dict(MARCH_PROPS)
            elif name == "march_stop_draw":
                ex["props"] = {"gladius": "shown per events", "scutum": "LeftHand", "pila": None}
            else:
                ex["props"] = dict(IN_HAND)
        if "base_pose" not in ex:
            ex["base_pose"] = ({"start": "march_carry", "end": "reen_guard_k"} if name == "march_stop_draw"
                               else ex.get("base_upper"))
    else:
        ex.setdefault("frontage_m", culture_frontage)
        ex.setdefault("base_pose", ex.get("base_upper"))
    for k in gp.EXTRAS_KEYS:
        ex.setdefault(k, {} if k == "events" else None)
    if ex != before:
        gp.write_glb(path, j, b)
    return name, ex, ex != before


def main():
    rep = {}
    changed = []
    for pack, root in (("hastatus", HAST), ("cultures", CULT)):
        for path in sorted(glob.glob(os.path.join(root, "clips_glb", "**", "*.glb"), recursive=True)):
            if ".FAILED." in path:
                continue
            j, _ = gp.read_glb(path)
            if "animations" not in j:
                continue
            name, ex, ch = fill(path, pack, 0.9)
            rel = os.path.relpath(path, ROOT)
            if ch:
                changed.append(rel)
            missing = [k for k in gp.EXTRAS_KEYS if k not in ex]
            rep[rel] = {"missing": missing, "events": sorted(ex["events"]), "state": ex["state"],
                        "base_pose": ex["base_pose"], "props": ex["props"]}
    for root in (HAST, CULT):
        sub = {k: v for k, v in rep.items() if k.startswith(os.path.basename(root))}
        with open(os.path.join(root, "previews", "meta_keys.json"), "w", encoding="utf-8") as fh:
            json.dump({"keys": list(gp.EXTRAS_KEYS), "clips": sub}, fh, indent=1, ensure_ascii=False)
    bad = {k: v["missing"] for k, v in rep.items() if v["missing"]}
    print("changed", len(changed), "of", len(rep), "| missing keys:", bad or "none")
    for c in changed:
        print("  ", c, rep[c]["events"], rep[c]["state"])


if __name__ == "__main__":
    main()
