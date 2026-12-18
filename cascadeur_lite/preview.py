"""0.42: one-call preview and numbers for a clip, headless.

audit(): the numbers a clip is judged by (foot slip on planted feet, the body through the
floor, the loop's seam, the straightest knee, how wide the fighter is across the file, his
self-clips).
preview_audit(): the same numbers in audit.json, plus storyboards (PNG sheets of frames on a
checkered floor, 0.5 m cells) from each camera: "right_34" (his right front three-quarter,
following the hips), "front_lane" (straight from the front, orthographic, the file's lane
drawn on the floor), and with speeds=[...] a sheet of the clip on lanes side by side, each
carried forward at its own speed (an in-place cycle whose feet slip on a lane is too fast or
too slow for it). Storyboards, not video: a sheet renders in seconds on a CPU (Cycles) and can
be read at a glance.
"""
import json
import math
import os
import tempfile

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import clearance, grip, mapping


def _pts(arm, m, keys):
    W = arm.matrix_world
    out = {}
    for k in keys:
        n = m.get(k)
        pb = arm.pose.bones.get(n) if n else None
        if pb is not None:
            out[k] = W @ pb.head
    return out


def _fwd(arm):
    """The fighter's forward on the floor: up x his right (his right is armature -X; an import
    may have turned the armature object, so its own -Y is not always forward)."""
    X = arm.matrix_world.to_3x3() @ Vector((1, 0, 0))
    X.z = 0.0
    return Vector((0, 0, 1)).cross(-X.normalized()).normalized()


def _foot_slip(series, root, plant_h=0.008, gate=None):
    """Largest drift (m) of a planted point: planted while it is within plant_h of its lowest
    (and, with gate, while the gate's points are planted too)."""
    z = np.array([p.z for p in series])
    zmin = z.min()
    best, start = 0.0, None
    for i, p in enumerate(series):
        q = p + root[i]
        if z[i] <= zmin + plant_h and (gate is None or gate[i]):
            if start is None:
                start = q
            best = max(best, Vector((q.x - start.x, q.y - start.y)).length)
        else:
            start = None
    return best


def _planted(series, plant_h=0.008):
    z = np.array([p.z for p in series])
    return list(z <= z.min() + plant_h)


def audit(armature, frames=None, shield=None, weapon=None, lane_width_m=0.78, root_speed=None,
          speeds=None, floor_z=0.0, loop=True, clips=True):
    """See the module. root_speed (m/s): an in-place cycle carried forward at that speed for
    the slip. speeds: the slip on each of those speeds too ("lanes"). Returns the dict that
    preview_audit writes as audit.json."""
    sc = bpy.context.scene
    arm = clearance._armobj(armature)
    m = mapping.get_map(arm, bpy.data.texts)
    a, b = (int(frames[0]), int(frames[1])) if frames else (sc.frame_start, sc.frame_end)
    fps = sc.render.fps / sc.render.fps_base
    sh = grip._obj(shield) if shield else None
    wp = grip._obj(weapon) if weapon else None
    if sh is None and wp is None:
        sh, wp = clearance._auto_props(arm)
    B = clearance.Body(arm, sh, wp)
    bodies = clearance._body_meshes(arm)
    fwd = _fwd(arm)
    feet = {k: [] for k in ("foot_L", "toe_L", "foot_R", "toe_R")}
    knee, pen, width, width_sh = 0.0, 0.0, 0.0, 0.0
    pose0 = pose1 = None
    W = arm.matrix_world
    for f in range(a, b + 1):
        sc.frame_set(f)
        P = _pts(arm, m, list(feet) + ["thigh_L", "shin_L", "thigh_R", "shin_R", "hips"])
        for k in feet:
            if k in P:
                feet[k].append(P[k].copy())
        for s in "LR":
            if all(k in P for k in ("thigh_" + s, "shin_" + s, "foot_" + s)):
                u = P["thigh_" + s] - P["shin_" + s]
                v = P["foot_" + s] - P["shin_" + s]
                knee = max(knee, math.degrees(u.angle(v)))
        # how wide across the file: arms, hands and the weapon (and with the shield)
        xs = []
        for s in "LR":
            for k, r in (("upper_arm_" + s, B.radius["upper_arm_" + s]), ("forearm_" + s, B.radius["upper_arm_" + s]),
                         ("hand_" + s, 0.04)):
                p = B.pt(k)
                if p is not None:
                    x = B.lane_x(p)
                    xs += [x - r, x + r]
        xs += [B.lane_x(p) for p in B.weapon_pts()]
        if xs:
            width = max(width, max(xs) - min(xs))
        if sh is not None:
            Ms = sh.matrix_world
            xs2 = xs + [B.lane_x(Ms @ Vector(c)) for c in sh.bound_box]
            width_sh = max(width_sh, max(xs2) - min(xs2))
        # the floor: the deformed body's lowest point
        dg = bpy.context.evaluated_depsgraph_get()
        for ob in bodies:
            e = ob.evaluated_get(dg)
            me = e.to_mesh()
            co = np.empty(len(me.vertices) * 3)
            me.vertices.foreach_get("co", co)
            Mw = np.array(ob.matrix_world)
            z = co.reshape(-1, 3) @ Mw[2, :3] + Mw[2, 3]
            pen = max(pen, float(floor_z - z.min()))
            e.to_mesh_clear()
        if f in (a, b):
            Hh = W @ arm.pose.bones[m["hips"]].head
            pose = {pb.name: (W @ pb.matrix) for pb in arm.pose.bones}
            for k, M in pose.items():
                M = M.copy()
                M.translation = M.translation - Vector((Hh.x, Hh.y, 0.0))
                pose[k] = M
            if f == a:
                pose0 = pose
            else:
                pose1 = pose

    def slip(v):
        n = len(next(iter(feet.values())))
        root = [fwd * (v * i / fps) for i in range(n)] if v else [Vector()] * n
        out = 0.0
        for sd in "LR":
            ball, ank = feet["toe_" + sd], feet["foot_" + sd]
            if ball:
                out = max(out, _foot_slip(ball, root))          # the ball: flat foot and push-off
            if ball and ank:
                out = max(out, _foot_slip(ank, root, gate=_planted(ball)))   # the heel: flat foot
        return out

    out = {"frames": [a, b], "fps": fps,
           "foot_slip_max_mm": round(slip(root_speed) * 1000, 2),
           "floor_penetration_max_mm": round(max(0.0, pen) * 1000, 2)}
    if loop and pose0 and pose1:
        dp = max((pose0[k].translation - pose1[k].translation).length for k in pose0)
        dr = max(math.degrees(pose0[k].to_quaternion().rotation_difference(pose1[k].to_quaternion()).angle)
                 for k in pose0)
        out["loop_pos_delta_mm"] = round(dp * 1000, 3)
        out["loop_rot_delta_deg"] = round(min(dr, 360 - dr), 3)
    else:
        out["loop_pos_delta_mm"] = out["loop_rot_delta_deg"] = None
    out["max_knee_lock_deg"] = round(knee, 2)
    out["lane_width_max_m"] = round(width, 3)
    if sh is not None:
        out["lane_width_with_shield_max_m"] = round(width_sh, 3)
    out["lane_width_m"] = lane_width_m
    if speeds:
        out["lanes"] = [{"speed_mps": float(v), "foot_slip_max_mm": round(slip(float(v)) * 1000, 2)}
                        for v in speeds]
    out["self_clips"] = clearance.check(arm, (a, b), sh, wp, lane_width_m=lane_width_m) if clips else []
    return out


# ---------------------------------------------------------------------------------------------
# storyboards

def _mat(name, rgb):
    mt = bpy.data.materials.new(name)
    mt.diffuse_color = (*rgb, 1.0)
    mt.use_nodes = True
    bsdf = mt.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.8
    return mt


def _floor(col, centre, size=(8.0, 14.0), cell=0.5, z=0.0):
    nx, ny = int(size[0] / cell), int(size[1] / cell)
    x0, y0 = centre.x - nx * cell / 2, centre.y - ny * cell / 2
    verts, faces, mats = [], [], []
    for i in range(nx):
        for j in range(ny):
            k = len(verts)
            xa, ya = x0 + i * cell, y0 + j * cell
            verts += [(xa, ya, z), (xa + cell, ya, z), (xa + cell, ya + cell, z), (xa, ya + cell, z)]
            faces.append((k, k + 1, k + 2, k + 3))
            mats.append((i + j) % 2)
    me = bpy.data.meshes.new("CL_floor")
    me.from_pydata(verts, [], faces)
    me.materials.append(_mat("CL_floor_a", (0.78, 0.78, 0.76)))
    me.materials.append(_mat("CL_floor_b", (0.18, 0.18, 0.2)))
    me.polygons.foreach_set("material_index", mats)
    ob = bpy.data.objects.new("CL_floor", me)
    col.objects.link(ob)
    return ob


def _strip(col, a, b, w=0.03, z=0.002, rgb=(0.85, 0.1, 0.1)):
    d = (b - a)
    side = Vector((-d.y, d.x, 0)).normalized() * (w / 2)
    me = bpy.data.meshes.new("CL_lane")
    me.from_pydata([a - side + Vector((0, 0, z)), b - side + Vector((0, 0, z)),
                    b + side + Vector((0, 0, z)), a + side + Vector((0, 0, z))], [], [(0, 1, 2, 3)])
    me.materials.append(_mat("CL_lane", rgb))
    ob = bpy.data.objects.new("CL_lane", me)
    col.objects.link(ob)
    return ob


def _sheet(paths, cols, out_png):
    """Tiles (same size) in rows of `cols` into one PNG."""
    imgs = []
    for p in paths:
        im = bpy.data.images.load(p)
        w, h = im.size
        px = np.empty(w * h * 4, dtype=np.float32)
        im.pixels.foreach_get(px)
        imgs.append(px.reshape(h, w, 4))
        bpy.data.images.remove(im)
    h, w = imgs[0].shape[:2]
    rows = int(math.ceil(len(imgs) / float(cols)))
    sheet = np.ones((rows * h, cols * w, 4), dtype=np.float32)
    for i, px in enumerate(imgs):
        r, c = divmod(i, cols)
        # pixels run bottom-up: the first row of tiles goes on top
        sheet[(rows - 1 - r) * h:(rows - r) * h, c * w:(c + 1) * w] = px
    out = bpy.data.images.new("CL_sheet", cols * w, rows * h, alpha=True)
    out.pixels.foreach_set(sheet.ravel())
    out.filepath_raw = out_png
    out.file_format = "PNG"
    out.save()
    bpy.data.images.remove(out)
    return {"path": out_png, "size": [cols * w, rows * h], "tiles": len(imgs)}


def _copy_fighter(arm, col, name):
    """The armature and its skinned meshes, sharing the animation."""
    a2 = arm.copy()
    a2.name = name
    col.objects.link(a2)
    for o in clearance._body_meshes(arm):
        o2 = o.copy()
        o2.parent = a2
        for md in o2.modifiers:
            if md.type == "ARMATURE":
                md.object = a2
        o2.hide_render = False
        col.objects.link(o2)
    a2.hide_render = False
    return a2


def preview_audit(out_dir, armature=None, frames=None, cameras=("right_34", "front_lane"),
                  speeds=None, shield=None, weapon=None, lane_width_m=0.78, root_speed=None,
                  tiles=8, cols=4, tile_px=(300, 400), samples=8, floor_z=0.0, render=True):
    """See the module. Writes out_dir/audit.json and out_dir/storyboard_<camera>.png (and
    storyboard_speeds.png). Returns {"audit", "audit_json", "storyboards": [...]}."""
    sc = bpy.context.scene
    arm = clearance._armobj(armature)
    m = mapping.get_map(arm, bpy.data.texts)
    a, b = (int(frames[0]), int(frames[1])) if frames else (sc.frame_start, sc.frame_end)
    os.makedirs(out_dir, exist_ok=True)
    au = audit(arm, (a, b), shield, weapon, lane_width_m=lane_width_m, root_speed=root_speed,
               speeds=speeds, floor_z=floor_z)
    jp = os.path.join(out_dir, "audit.json")
    with open(jp, "w") as fh:
        json.dump(au, fh, indent=1)
    res = {"audit": au, "audit_json": jp, "storyboards": []}
    if not render:
        return res

    # a preview collection, and the scene's settings put back afterwards
    keep = {"engine": sc.render.engine, "x": sc.render.resolution_x, "y": sc.render.resolution_y,
            "pct": sc.render.resolution_percentage, "cam": sc.camera, "world": sc.world,
            "fp": sc.render.filepath, "frame": sc.frame_current, "stamp": sc.render.use_stamp}
    col = bpy.data.collections.new("CL_preview")
    sc.collection.children.link(col)
    hidden = []
    try:
        sc.render.engine = "CYCLES"
        sc.cycles.samples = int(samples)
        sc.cycles.use_denoising = False
        sc.cycles.device = "CPU"
        sc.render.resolution_x, sc.render.resolution_y = int(tile_px[0]), int(tile_px[1])
        sc.render.resolution_percentage = 100
        sc.render.use_stamp = True
        for k in dir(sc.render):
            if k.startswith("use_stamp_") and k not in ("use_stamp_frame", "use_stamp_labels"):
                try:
                    setattr(sc.render, k, False)
                except (AttributeError, TypeError):
                    pass
        sc.render.use_stamp_frame = True
        sc.render.stamp_font_size = 14
        w = bpy.data.worlds.new("CL_preview_world")
        w.color = (0.55, 0.57, 0.62)
        w.use_nodes = True
        bg = w.node_tree.nodes.get("Background")
        if bg is not None:
            bg.inputs[0].default_value = (0.55, 0.57, 0.62, 1.0)
            bg.inputs[1].default_value = 0.9
        sc.world = w
        sun = bpy.data.objects.new("CL_sun", bpy.data.lights.new("CL_sun", "SUN"))
        sun.data.energy = 3.0
        sun.rotation_euler = (0.75, 0.15, 0.6)
        col.objects.link(sun)
        sc.frame_set(a)
        hips0 = arm.matrix_world @ arm.pose.bones[m["hips"]].head
        W3 = arm.matrix_world.to_3x3()
        X = W3 @ Vector((1, 0, 0))
        X.z = 0.0
        X.normalize()
        F = _fwd(arm)
        _floor(col, hips0, z=floor_z)
        cam = bpy.data.objects.new("CL_cam", bpy.data.cameras.new("CL_cam"))
        col.objects.link(cam)
        sc.camera = cam
        pick = sorted({int(round(a + (b - a) * i / max(1, tiles - 1))) for i in range(tiles)})
        tmp = tempfile.mkdtemp(prefix="cl_sb_")

        def shoot(tag, place):
            paths = []
            for f in pick:
                sc.frame_set(f)
                place(f)
                p = os.path.join(tmp, f"{tag}_{f:04d}.png")
                sc.render.filepath = p
                bpy.ops.render.render(write_still=True)
                paths.append(p)
            sb = _sheet(paths, cols, os.path.join(out_dir, f"storyboard_{tag}.png"))
            sb["camera"], sb["frames"] = tag, pick
            res["storyboards"].append(sb)

        def hips():
            return arm.matrix_world @ arm.pose.bones[m["hips"]].head

        if "front_lane" in cameras:
            half = 0.5 * lane_width_m
            for sg in (-1, 1):
                c0 = hips0 + X * (sg * half)
                c0.z = floor_z
                _strip(col, c0 - F * 4.0, c0 + F * 7.0)
        for cname in cameras:
            if cname == "right_34":
                def place(f):
                    h = hips()
                    pos = h + (-X * 2.3 + F * 2.3) + Vector((0, 0, 0.45))
                    cam.data.type = "PERSP"
                    cam.data.lens = 45
                    cam.location = pos
                    cam.rotation_euler = ((h + Vector((0, 0, 0.05))) - pos).to_track_quat("-Z", "Y").to_euler()
            elif cname == "front_lane":
                def place(f):
                    h = hips()
                    c = hips0 + F * (h - hips0).dot(F)
                    # straight from the front, tilted 25 degrees down so the lane lines show
                    look = Vector((c.x, c.y, floor_z + 0.8))
                    d = (-F * math.cos(math.radians(25)) + Vector((0, 0, -math.sin(math.radians(25))))).normalized()
                    pos = look - d * 6.0
                    cam.data.type = "ORTHO"
                    cam.data.ortho_scale = 2.4
                    cam.location = pos
                    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
            else:
                continue
            shoot(cname, place)

        if speeds:
            # lanes side by side, each carried forward at its speed (an in-place cycle)
            fps = sc.render.fps / sc.render.fps_base
            for o in list(col.objects):
                if o.name.startswith("CL_lane"):
                    bpy.data.objects.remove(o, do_unlink=True)
            for o in [arm] + clearance._body_meshes(arm) + [o for o in bpy.data.objects if o.get(grip.TAG)]:
                if not o.hide_render:
                    o.hide_render = True
                    hidden.append(o)
            carriers = []
            n = len(speeds)
            for i, v in enumerate(speeds):
                e = bpy.data.objects.new(f"CL_lane_{i}", None)
                col.objects.link(e)
                a2 = _copy_fighter(arm, col, f"CL_lane_fighter_{i}")
                a2.parent = e
                a2.matrix_parent_inverse = Matrix()
                off = X * ((i - (n - 1) / 2.0) * 1.6)
                prefs = bpy.context.preferences.edit
                interp = prefs.keyframe_new_interpolation_type
                prefs.keyframe_new_interpolation_type = "LINEAR"
                for ff, t in ((a, 0.0), (b, (b - a) / fps)):
                    e.location = off + F * (float(v) * t)
                    e.keyframe_insert("location", frame=ff)
                prefs.keyframe_new_interpolation_type = interp
                carriers.append(e)
            vmid = float(sorted(speeds)[len(speeds) // 2])

            def place(f):
                t = (f - a) / fps
                c = hips0 + F * (vmid * t)
                cam.data.type = "ORTHO"
                cam.data.ortho_scale = 1.6 * n + 1.2
                # from his right and high above: the lanes one behind the other, all in view
                cam.location = c - X * 4.0 + Vector((0, 0, 7.0))
                cam.rotation_euler = ((c + Vector((0, 0, -0.2))) - cam.location).to_track_quat("-Z", "Y").to_euler()
            shoot("speeds", place)
    finally:
        for o in hidden:
            o.hide_render = False
        for o in list(col.objects):
            bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.collections.remove(col)
        sc.render.engine = keep["engine"]
        sc.render.resolution_x, sc.render.resolution_y = keep["x"], keep["y"]
        sc.render.resolution_percentage = keep["pct"]
        sc.camera, sc.world, sc.render.filepath = keep["cam"], keep["world"], keep["fp"]
        sc.render.use_stamp = keep["stamp"]
        sc.frame_set(keep["frame"])
    return res
