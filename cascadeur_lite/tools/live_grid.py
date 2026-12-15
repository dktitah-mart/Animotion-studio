"""Cascadeur Lite liveliness grid (0.28): one clip at several liveliness settings, for an
agent (or a person) to compare side by side.

    blender -b --python cascadeur_lite/tools/live_grid.py -- --model hero.glb --kind walk \\
        --grid arms=0.8,1,1.4 trunk=1,1.6 --out out/
    python cascadeur_lite/tools/live_grid.py -- ...      (with the bpy module)

--kind: walk | start | stop | turn | ease | guard | idle | thrust | cut | shield_bash.
--grid: part=v1,v2,... for any of all, arms, trunk, pelvis, head; every combination is made.
--values 0.6,1,1.4: plain overall values instead of a grid.
--set key=value (repeatable): passed on to the clip, e.g. --set gait=brisk --set load=march.
Writes <out>/<kind>_live.glb (the model with one action per variant, named
<kind>_<label>), one <kind>_<label>.anim.json per variant and live_report.json (label, live,
note and a few numbers per variant). See core/live.py for what each part moves."""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import bpy  # noqa: E402

try:
    import cascadeur_lite as cl  # noqa: E402
except ImportError:
    import importlib
    cl = importlib.import_module("bl_ext.user_default.cascadeur_lite")
api = cl.api
aj = cl.core.animjson


def _num(v):
    try:
        return float(v)
    except ValueError:
        return v


def main(argv):
    ap = argparse.ArgumentParser(description="liveliness grid")
    ap.add_argument("--model", required=True)
    ap.add_argument("--kind", default="walk")
    ap.add_argument("--grid", nargs="*", default=[])
    ap.add_argument("--values", default=None)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--out", default="live_out")
    ap.add_argument("--fps", type=int, default=30)
    a = ap.parse_args(argv)
    if a.values:
        variants = [float(x) for x in a.values.split(",")]
    elif a.grid:
        variants = {}
        for g in a.grid:
            k, v = g.split("=", 1)
            variants[k] = [float(x) for x in v.split(",")]
    else:
        variants = [0.6, 1.0, 1.4]
    kw = {}
    for s in a.set:
        k, v = s.split("=", 1)
        kw[k] = _num(v)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        cl.register()
    except ValueError:
        pass
    sc = bpy.context.scene
    sc.render.fps = a.fps
    ext = os.path.splitext(a.model)[1].lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=a.model)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=a.model)
    else:
        raise SystemExit("model: GLB, glTF or FBX")
    arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    if arm.animation_data and arm.animation_data.action:
        arm.animation_data.action = None
    os.makedirs(a.out, exist_ok=True)
    report = []
    for v in api.live_variants(a.kind, variants, armature=arm.name, **kw):
        name = f"{a.kind}_{v['label']}"
        doc = v["doc"]
        api.import_json(doc, armature=arm.name, frames="keys")
        act = arm.animation_data.action
        act.name = name
        act.use_fake_user = True
        act.use_frame_range = True
        act.frame_start, act.frame_end = doc["frame_range"]
        act.use_cyclic = bool(doc.get("loop"))
        tr = arm.animation_data.nla_tracks.new()
        tr.name = name
        tr.strips.new(name, int(act.frame_start), act)
        tr.mute = True
        arm.animation_data.action = None
        aj.dump(doc, os.path.join(a.out, name + ".anim.json"))
        report.append({"action": name, "label": v["label"], "live": doc.get("live") or "default",
                       "frames": doc["frame_range"], "note": doc.get("note")})
    glb = os.path.join(a.out, f"{a.kind}_live.glb")
    bpy.ops.export_scene.gltf(filepath=glb, export_format="GLB", export_animations=True,
                              export_animation_mode="ACTIONS", export_force_sampling=True,
                              export_frame_step=1, export_anim_single_armature=True, export_skins=True)
    with open(os.path.join(a.out, "live_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print("LIVE_GRID", glb, len(report), "variants")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    main(argv)
    sys.stdout.flush()
    os._exit(0)
