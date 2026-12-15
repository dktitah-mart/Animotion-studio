"""Cascadeur Lite batch runner (0.13, 0.14): one reaction preset over many clips at once.

    blender -b --python cascadeur_lite/tools/batch.py -- --preset shield_push_back \\
        --frame 20 --strength 1.2 --out out/ clips/*.glb
    python cascadeur_lite/tools/batch.py ...        (with the bpy module, the same arguments)

Each clip is opened in an empty scene (GLB/glTF, FBX or BVH), gets the preset on top of
its own motion (frames before the hit stay exactly as they were) and is written to
--out as GLB (and as a Kimodo NPZ with --npz). A report.json lists every clip with what
was done or the error, so one bad clip does not stop the run.

Per-clip settings: --jobs jobs.json, a list of objects with "clip" and any of preset,
frame, strength, yaw, direction, side, step, fix, fall_yaw, out. Values given on the
command line are the defaults for every job.

Presets: shield_push_back, parry_arm_out, attacker_recoil (see api.hit_preset).
--preset none: no reaction (with --fix or --fall-yaw only).
--fix: run Fix (contacts, floor, flights) on the clip first.
--fall-yaw DEG: turn the clip's fall line by DEG about the body at --frame (see api.turn_fall).
"""
import argparse
import glob
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import bpy  # noqa: E402

try:
    import cascadeur_lite as cl  # noqa: E402
except ImportError:            # installed as an extension
    import importlib
    cl = importlib.import_module("bl_ext.user_default.cascadeur_lite")
api = cl.api


def _args(argv):
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    elif bpy.app.background and argv and argv[0].endswith(("blender", "blender.exe")):
        argv = []
    else:
        argv = argv[1:]
    p = argparse.ArgumentParser(description="Cascadeur Lite batch: one preset, many clips")
    p.add_argument("clips", nargs="*", help="clip files or glob patterns")
    p.add_argument("--preset", default="shield_push_back")
    p.add_argument("--frame", type=int, help="the hit frame in every clip")
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--yaw", type=float, default=0.0, help="turn the push, degrees (+ left)")
    p.add_argument("--direction", help="push direction as x,y,z (default: from the front)")
    p.add_argument("--side", choices=("L", "R"), help="the arm (default: the preset's)")
    p.add_argument("--step", default="preset", help='"preset", "auto", "none" or metres')
    p.add_argument("--duration", type=float, default=1.0, help="reaction length, seconds")
    p.add_argument("--fix", action="store_true", help="Fix the clip before the reaction")
    p.add_argument("--fall-yaw", type=float, default=None, dest="fall_yaw")
    p.add_argument("--jobs", help="a JSON list of per-clip jobs")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--npz", action="store_true", help="also write a Kimodo NPZ")
    p.add_argument("--suffix", default="", help="added to the output names")
    return p.parse_args(argv)


def _step(v):
    if v in (None, "none", "None", "off", False):
        return None
    if v in ("preset", "auto"):
        return v
    return float(v)


def _open(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        cl.register()
    except ValueError:
        pass
    ext = os.path.splitext(path)[1].lower()
    if ext in (".glb", ".gltf"):
        return api.import_kimodo_glb(path)["armature"]
    before = set(bpy.data.objects)
    if ext == ".fbx":
        import addon_utils
        addon_utils.enable("io_scene_fbx", default_set=True)
        bpy.ops.import_scene.fbx(filepath=path)
    elif ext == ".bvh":
        import addon_utils
        addon_utils.enable("io_anim_bvh", default_set=True)
        bpy.ops.import_anim.bvh(filepath=path, update_scene_fps=True, update_scene_duration=True)
    else:
        raise ValueError(f"unknown clip type {ext} (glb, gltf, fbx, bvh)")
    arms = [o for o in bpy.data.objects if o not in before and o.type == "ARMATURE"]
    if not arms:
        raise ValueError("no armature in the file")
    arm = arms[0]
    act = arm.animation_data.action if arm.animation_data else None
    if act is not None:
        a, b = act.frame_range
        bpy.context.scene.frame_start, bpy.context.scene.frame_end = int(a), int(b)
    return arm.name


def _save(arm, out_base, npz):
    sc = bpy.context.scene
    files = []
    for o in bpy.context.view_layer.objects:
        o.select_set(True)
    path = out_base + ".glb"
    kw = dict(filepath=path, export_format="GLB", export_animations=True,
              export_frame_range=True, export_force_sampling=True)
    try:
        bpy.ops.export_scene.gltf(**kw, export_anim_single_armature=True)
    except TypeError:
        bpy.ops.export_scene.gltf(**kw)
    files.append(path)
    if npz:
        try:
            api.export_kimodo_npz(out_base + ".npz", arm.name, frames=(sc.frame_start, sc.frame_end))
            files.append(out_base + ".npz")
        except Exception as e:  # noqa: BLE001 - not a SOMA skeleton
            files.append(f"npz skipped: {e}")
    return files


def run(job, out_dir, npz=False):
    t = time.time()
    rec = {"clip": job["clip"]}
    arm = _open(job["clip"])
    rec["armature"] = arm
    if job.get("fix"):
        rec["fix"] = {k: v for k, v in api.fix(arm).items() if isinstance(v, (int, float, str))}
    if job.get("fall_yaw") not in (None, 0, 0.0):
        rec["fall"] = api.turn_fall(arm, float(job["fall_yaw"]), frame=job.get("frame"))
    pre = job.get("preset", "shield_push_back")
    if pre and pre != "none":
        if job.get("frame") is None:
            raise ValueError("no hit frame: give --frame or \"frame\" in the job")
        d = job.get("direction")
        if isinstance(d, str):
            d = [float(x) for x in d.split(",")]
        o = api.hit_preset(pre, arm, frame=int(job["frame"]), strength=float(job.get("strength", 1.0)),
                           direction=d, yaw=float(job.get("yaw", 0.0)), step=_step(job.get("step", "preset")),
                           side=job.get("side"), duration=float(job.get("duration", 1.0)))
        rec["preset"] = o["info"]
    base = job.get("out") or os.path.splitext(os.path.basename(job["clip"]))[0] + job.get("suffix", "")
    rec["files"] = _save(bpy.data.objects[arm], os.path.join(out_dir, base), npz)
    rec["seconds"] = round(time.time() - t, 1)
    return rec


def main(argv=None):
    a = _args(sys.argv if argv is None else argv)
    os.makedirs(a.out, exist_ok=True)
    base = {"preset": a.preset, "frame": a.frame, "strength": a.strength, "yaw": a.yaw,
            "direction": a.direction, "side": a.side, "step": a.step, "fix": a.fix,
            "fall_yaw": a.fall_yaw, "duration": a.duration, "suffix": a.suffix}
    jobs = []
    if a.jobs:
        for j in json.load(open(a.jobs, encoding="utf8")):
            jj = dict(base)
            jj.update({k: v for k, v in j.items() if v is not None})
            jobs.append(jj)
    for pat in a.clips:
        for c in sorted(glob.glob(pat)) or [pat]:
            jobs.append(dict(base, clip=c))
    if not jobs:
        print("no clips given")
        return 2
    report, bad = [], 0
    for j in jobs:
        try:
            r = run(j, a.out, a.npz)
            r["ok"] = True
        except Exception as e:  # noqa: BLE001 - keep going, report it
            bad += 1
            r = {"clip": j.get("clip"), "ok": False, "error": str(e),
                 "trace": traceback.format_exc(limit=3)}
        report.append(r)
        print(("ok   " if r["ok"] else "FAIL ") + str(r["clip"]) + ("" if r["ok"] else "  " + r["error"]))
    with open(os.path.join(a.out, "report.json"), "w", encoding="utf8") as f:
        json.dump(report, f, indent=1, default=str)
    print(f"{len(jobs) - bad}/{len(jobs)} clips done, report: {os.path.join(a.out, 'report.json')}")
    return 1 if bad else 0


if __name__ == "__main__":
    code = main()
    if not bpy.app.binary_path:
        # 0.14: the bpy module crashes in its own teardown (Segfault 139 after the report
        # was written), so a python run leaves without it; the report and clips are on disk
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    sys.exit(code)
