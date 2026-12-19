"""Cascadeur Lite 0.55 (Vladimir's spec 053, their 0.53): the head forward.

reen_guard_k had the head (Neck + Head_d) turned 32 deg to the soldier's left of the chest, and every
stance clip copied it. This pass, run after any rebuild (it changes nothing the second time):
  1. every library pose (cascadeur_lite/poses/<culture>/*.json) whose head looks off both the chest
     and the line the man faces by more than 5 deg: turned to 3 deg left of the chest, half on the
     Neck, half on Head_d (their k34 stopgap); hips, chest, arms, hands and props untouched;
  2. every clip of hastatus_anim_pack and cultures_anim_pack: the same turn on its base-pose ends,
     eased across the clip (constant for a loop or a clip that starts and ends on the same pose, so
     mid-clip head motion, e.g. the helmet hit's snap on Head_d, keeps its peak); march / run loops
     without a base pose: the head held on the line of march (80 % of its swing off it removed).
The guard reference itself is reco_guard_ref/reen_guard_k_head.glb (fallfix.head_forward_glb).

    python hastatus_anim_pack/scripts/head_forward.py [--poses-only] [--clips a.glb,b.glb]   (from the repo root)
"""
import os
import sys
import glob
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, REPO)
from cascadeur_lite import gamepack as gp, poses, fallfix   # noqa: E402

B = gp.Body(os.path.join(REPO, "hastatus_anim_pack", "game_body", "body.glb"))
ARGS = sys.argv[1:]
report = {"poses": {}, "clips": {}}
LIM = gp.Limits(B)
for f in sorted(glob.glob(os.path.join(REPO, "cascadeur_lite", "poses", "*", "*.json"))):
    if os.path.basename(f) == "carriage.json":
        continue
    with open(f, encoding="utf-8") as fh:
        P = json.load(fh)
    if "bones" not in P:
        continue
    d = fallfix.head_forward_pose(P, B, limits=LIM)
    if d:
        P.setdefault("notes", []).append(f"0.55: head turned {d:+.1f} deg about the up axis (Neck and "
                                         "Head_d, half each unless that bends past a limit) to look forward, 3 deg left of the chest (spec 053)")
        with open(f, "w", encoding="utf-8") as fh:
            json.dump(P, fh, indent=1)
    report["poses"][os.path.relpath(f, REPO)] = d
    print("POSE", os.path.relpath(f, REPO), d)
HP = os.path.join(REPO, "hastatus_anim_pack", "props")
CP = os.path.join(REPO, "cultures_anim_pack", "props")
MODEL = {"gladius": "prop_01_LOD0.glb", "scutum": "prop_02_LOD0.glb",
         "pilum": "prop_pilum_heavy.glb"}
CMODEL = {"spear": "spear.glb", "aspis": "aspis.glb", "hoplon": "aspis.glb", "falcata": "falcata.glb",
          "longsword": "tool_longsword_gaul.glb", "thureos": "shield_gaul.glb", "iber_scutum": "shield_iberian.glb",
          "shield": "shield_iberian.glb", "knife": "tool_knife.glb", "bow": "tool_bow.glb", "sling": "tool_sling.glb",
          "pugio": "tool_knife.glb", "xiphos": "tool_knife.glb"}


def models(ex):
    out = {}
    for k, v in (ex.get("props") or {}).items():
        if v is None:          # not carried in this clip
            continue
        if k in ("pila", "pilum"):
            out["pilum"] = os.path.join(HP, "prop_pilum_heavy.glb")
        elif k in MODEL:
            out[k] = os.path.join(HP, MODEL[k])
        elif k in CMODEL:
            out[k] = os.path.join(CP, CMODEL[k])
    return out


def kind_of(name, ex):
    if not ex.get("once"):
        return "loop"
    if "death" in name:
        return "death"
    return "once"


def face_hits(path, name):
    """Frames where a prop crosses the Neck / Head_d skin (the face turned into it)."""
    j, _b = gp.read_glb(path)
    ex = j["animations"][0].get("extras") or {}
    try:
        r = gp.check_clip(path, os.path.join(REPO, "hastatus_anim_pack", "game_body", "body.glb"), kind_of(name, ex),
                          props=models(ex), accept={"culture": ex.get("culture", "roman")}, step=1)
    except Exception as e:        # noqa: BLE001
        print("CHECK ERR", name, repr(e)[:120])
        return set(), {}
    hits = set()
    for k, v in r.items():
        if k.endswith("_in_body_at") and v:
            for fr, _mm, where in v:
                if {"Head_d", "Neck"} & set(where):
                    hits.add(int(fr))
    return hits, r.get("lint_proxy")


if "--poses-only" not in ARGS:
    if "--clips" in ARGS:
        clips = ARGS[ARGS.index("--clips") + 1].split(",")
    else:
        clips = sorted(glob.glob(os.path.join(REPO, "hastatus_anim_pack", "clips_glb", "*.glb"))
                       + glob.glob(os.path.join(REPO, "cultures_anim_pack", "clips_glb", "*", "*.glb")))
    for f in clips:
        if "FAILED" in f or "body_vat" in f:
            continue
        name = os.path.basename(f)[:-4]
        with open(f, "rb") as fh:
            orig = fh.read()
        before, _l = face_hits(f, name)
        r = fallfix.head_forward_clip(f, B, limits=LIM)
        if r["turn_deg"] not in (0.0, [0.0, 0.0]):
            n = gp.Clip(f, B).n_frames
            scale = np.ones(n)
            for sigma in (2.0, 3.0, 4.5):
                hits = face_hits(f, name)[0] - before
                if not hits:
                    break
                for h in hits:          # the turn eased off around the frame the face met the prop
                    scale = np.minimum(scale, 1.0 - np.exp(-0.5 * ((np.arange(n) - h) / sigma) ** 2))
                scale[0] = scale[-1] = 1.0
                with open(f, "wb") as fh:
                    fh.write(orig)
                r = fallfix.head_forward_clip(f, B, limits=LIM, scale=scale)
            r["face_in_prop_frames_left"] = sorted(face_hits(f, name)[0] - before)
        report["clips"][os.path.relpath(f, REPO)] = r
        print("CLIP", os.path.relpath(f, REPO), json.dumps(r))
tag = ARGS[ARGS.index("--tag") + 1] if "--tag" in ARGS else "all"
with open(f"/tmp/head_forward_report_{tag}.json", "w") as fh:
    json.dump(report, fh, indent=1)
