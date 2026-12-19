"""0.53 (fix list 1): scan every exported clip of both packs for props crossing the skin, with the
edge-crossing check of gamepack (prop mesh edges against skin triangles, the body's own normals).
Props and the frames they are shown in come from each clip's extras ("props"): "sheathed" is not
checked, "frames a-b" limits the frames, "shown per events" starts at the <item>_show event and ends
at <item>_hide. Deaths are skipped (the falling man drops his kit), as in check_clip.

Usage: scan_prop_hits.py [glob ...]   -> one line per clip, previews/prop_hits.json"""
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "cascadeur_lite"))
import gamepack as gp  # noqa: E402

BODY = os.path.join(REPO, "hastatus_anim_pack", "game_body", "body.glb")
HAST_PROPS = os.path.join(REPO, "hastatus_anim_pack", "props")
CULT_PROPS = os.environ.get("CULTURES_PROPS") or os.path.join(REPO, "cultures_anim_pack", "props")
sys.path.insert(0, HERE)


def prop_file(item, culture):
    if culture:
        import culture_kit as K
        return K.prop_glb(item)
    return os.path.join(HAST_PROPS, gp.ITEMS[item]["file"])


def frames_of(desc, events, item, n):
    d = str(desc)
    if "sheathed" in d:
        return None
    m = re.search(r"frames (\d+)-(\d+)", d)
    if m:
        return range(int(m.group(1)), int(m.group(2)) + 1)
    if "per events" in d:
        ev = events or {}
        a = (ev.get(f"{item}_show") or {}).get("frame", 0)
        b = (ev.get(f"{item}_hide") or {}).get("frame", n - 1)
        if (ev.get(f"{item}_hide") or {}).get("frame") is not None and a > b:      # shown at the start
            return [k for k in range(n) if k <= b or k >= a]
        return range(a, b + 1)
    return range(n)


def scan(f, body):
    clip = gp.Clip(f, body)
    ex = clip.extras or {}
    if "death" in os.path.basename(f):
        return None
    culture = ex.get("culture")
    times = clip.times()
    items = {}
    for it, desc in (ex.get("props") or {}).items():
        if it not in gp.ITEMS:
            continue
        fr = frames_of(desc, ex.get("events"), it, len(times))
        if fr is None:
            continue
        pf = prop_file(it, culture)
        pts = gp.model_points(pf)
        mv, mt = gp.model_mesh(pf)
        items[it] = (gp.prop_xf(it, pts.min(0), pts.max(0)), mv, gp.mesh_edges(mt),
                     ~gp.skin_skip_mask(body, gp.ITEMS[it]["socket"]), set(fr))
    out = {}
    for k, t in enumerate(times):
        live = [it for it, v in items.items() if k in v[4]]
        if not live:
            continue
        g = body.globals(clip, t)
        V, N = body.skin(g, normals=True)
        for it in live:
            xf, mv, me, keep, _ = items[it]
            G = g[body.names[gp.ITEMS[it]["socket"]]] @ xf
            P = mv @ G[:3, :3].T + G[:3, 3]
            d, vi, nx, cr = gp.prop_cross_depth(V, N, body.tris, keep[body.tris].all(1), P, me)
            if nx:
                o = out.setdefault(it, {"frames": [], "mm": 0.0, "where": set()})
                o["frames"].append(k)
                o["mm"] = max(o["mm"], round(1000 * d, 1))
                o["where"] |= {str(body.dominant[c]) for c in cr}
    for o in out.values():
        o["where"] = sorted(o["where"])
    return out


if __name__ == "__main__":
    pats = sys.argv[1:] or [os.path.join(REPO, "hastatus_anim_pack", "clips_glb", "*.glb"),
                            os.path.join(REPO, "cultures_anim_pack", "clips_glb", "*", "*.glb")]
    body = gp.Body(BODY)
    res = {}
    for pat in pats:
        for f in sorted(glob.glob(pat)):
            if f.endswith("body_vat_safe.glb"):
                continue
            try:
                r = scan(f, body)
            except Exception as e:      # noqa: BLE001
                print(os.path.relpath(f, REPO), "ERROR", e, flush=True)
                continue
            if r is None:
                continue
            key = os.path.relpath(f, REPO)
            res[key] = r
            print(key, "OK" if not r else {it: (len(o["frames"]), o["mm"], o["where"][:3]) for it, o in r.items()},
                  flush=True)
    with open(os.path.join(REPO, "cultures_anim_pack", "previews", "prop_hits.json"), "w") as fh:
        json.dump(res, fh, indent=1)
