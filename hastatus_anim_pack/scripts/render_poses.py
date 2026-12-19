"""0.45 storyboard of the pose library: each named pose of cascadeur_lite/poses/<culture>/ on
game_body/body.glb, 3/4 front and side, with its props seated by the props.gd rule; plus a test
tile of the forearm-strapped mount (cascadeur_lite.mount) with a 90 cm round board.

    blender python:  python render_poses.py -- [--culture roman] [--out PNG]
"""
import os
import sys
import math
import shutil
import subprocess

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(PACK))
from cascadeur_lite import gamepack as gp, poses, mount  # noqa: E402

ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
CULTURE = ARGS[ARGS.index("--culture") + 1] if "--culture" in ARGS else "roman"
OUT = ARGS[ARGS.index("--out") + 1] if "--out" in ARGS else os.path.join(PACK, "previews", f"poses_{CULTURE}_sheet.png")
BODY = os.path.join(PACK, "game_body", "body.glb")
PROPS = {"gladius": os.path.join(PACK, "props", "prop_01_LOD0.glb"), "scutum": os.path.join(PACK, "props", "prop_02_LOD0.glb")}
C4 = Matrix(((1, 0, 0, 0), (0, 0, 1, 0), (0, -1, 0, 0), (0, 0, 0, 1)))
C4i = C4.inverted()
M = lambda a: Matrix(np.asarray(a, float).tolist())

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
B = gp.Body(BODY)
L = gp.Limits(B)


def import_glb(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    return [o for o in bpy.data.objects if o not in before]


new = import_glb(BODY)
arm = [o for o in new if o.type == "ARMATURE"][0]
E = {}
for b_ in arm.data.bones:
    if b_.name in B.names:
        E[b_.name] = (arm.matrix_world @ b_.matrix_local).inverted() @ C4i @ M(B.rest_g[B.names[b_.name]])


def pose_rig(P):
    g = poses.globals_of(B, poses.locals_of(B, P))
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()
    by_idx = {B.names[n]: n for n in E}
    for i in B.order:
        bn = by_idx.get(i)
        if bn is None:
            continue
        t, q, _s = M(g[i]).decompose()
        arm.pose.bones[bn].matrix = arm.matrix_world.inverted() @ C4i @ Matrix.LocRotScale(t, q, None) @ E[bn].inverted()
        bpy.context.view_layer.update()
    return g


def solid(name, objs):
    """One mesh object at identity with the imported meshes' geometry (Blender space)."""
    ms = [o for o in objs if o.type == "MESH"]
    bpy.ops.object.select_all(action="DESELECT")
    for o in ms:
        o.select_set(True)
    bpy.context.view_layer.objects.active = ms[0]
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if len(ms) > 1:
        bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active
    o.name = name
    for x in objs:
        if x is not o and x.name in bpy.data.objects:
            bpy.data.objects.remove(x, do_unlink=True)
    return o


def mesh_gltf(name, V, F, color):
    me = bpy.data.meshes.new(name)
    me.from_pydata([(x, -z, y) for x, y, z in V], [], F)
    o = bpy.data.objects.new(name, me)
    sc.collection.objects.link(o)
    o.color = color
    return o


def cylinder(r, z0, z1, n=16, axis=1):
    """Vertices/faces of a closed cylinder along model `axis` (glTF model space)."""
    V, F = [], []
    for z in (z0, z1):
        for i in range(n):
            a = 2 * math.pi * i / n
            p = [r * math.cos(a), r * math.sin(a)]
            p.insert(axis, z)
            V.append(p)
    for i in range(n):
        j = (i + 1) % n
        F.append((i, j, n + j, n + i))
    F.append(tuple(range(n))[::-1])
    F.append(tuple(range(n, 2 * n)))
    return V, F


prop_obj = {k: solid(k, import_glb(p)) for k, p in PROPS.items()}
aabb = {k: (gp.model_points(p).min(0), gp.model_points(p).max(0)) for k, p in PROPS.items()}
pil = []
for k in range(2):
    V, F = cylinder(0.011, -0.95, 1.05, axis=0)          # along the hand's +X (the shaft), grip at 0
    pil.append(mesh_gltf(f"pilum{k}", V, F, (0.45, 0.32, 0.2, 1)))
V, F = cylinder(0.45, -0.015, 0.015, n=40, axis=2)      # model Z = the face's normal
disc = mesh_gltf("aspis_test", V, F, (0.55, 0.42, 0.25, 1))
for o in list(prop_obj.values()) + pil + [disc]:
    o.matrix_world = Matrix.Identity(4)


def seat(o, G_sock, xf):
    o.matrix_world = C4i @ M(G_sock @ xf) @ C4


def show(o, on):
    o.hide_render = not on


# ---------------------------------------------------------------- stage
bpy.ops.mesh.primitive_plane_add(size=6, location=(0, 0, gp.FLOOR))
floor = bpy.context.active_object
floor.color = (0.82, 0.8, 0.76, 1)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.lens = 50
tgt = bpy.data.objects.new("tgt", None)
sc.collection.objects.link(tgt)
con = cam.constraints.new("TRACK_TO")
con.target, con.track_axis, con.up_axis = tgt, "TRACK_NEGATIVE_Z", "UP_Y"
sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.cycles.samples = 12
sc.cycles.use_denoising = True
sc.cycles.max_bounces = 3
sc.view_settings.view_transform = "AgX"
sc.render.resolution_x, sc.render.resolution_y = 480, 640
world = bpy.data.worlds.new("World")
sc.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.55, 0.65, 0.78, 1.0)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.8
bpy.ops.object.light_add(type="SUN", location=(5.0, -5.0, 8.0))
sun = bpy.context.active_object
sun.data.energy = 3.5
sun.rotation_euler = (math.radians(48.0), math.radians(12.0), math.radians(-38.0))
objcol = bpy.data.materials.new("objcol")
objcol.use_nodes = True
_nt = objcol.node_tree
_oi = _nt.nodes.new("ShaderNodeObjectInfo")
_nt.links.new(_oi.outputs["Color"], _nt.nodes["Principled BSDF"].inputs["Base Color"])
_nt.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.7
for o in list(prop_obj.values()) + pil + [disc, floor]:
    o.data.materials.clear()
    o.data.materials.append(objcol)
prop_obj["gladius"].color = (0.75, 0.75, 0.78, 1)
prop_obj["scutum"].color = (0.6, 0.12, 0.1, 1)
VIEWS = [("q34", Vector((2.0, -3.4, 1.35))), ("side", Vector((3.6, 0.0, 1.1)))]

tiles = []
root = "/tmp/pose_tiles"
if os.path.isdir(root):
    shutil.rmtree(root)
os.makedirs(root)
names = [n for n in ("reen_guard_k", "relaxed", "march_carry", "pila_carry") if n in poses.names(CULTURE)]
names += [n for n in poses.names(CULTURE) if n not in names]
cases = [(n, poses.load(CULTURE, n)) for n in names]
# the forearm mount on a test pose: the left wrist brought in front of the chest, wrist straight
P0 = poses.load(CULTURE, "reen_guard_k")
hx, hz = poses.measures(B, P0)["hips_xz"]
Pt, _r = poses.reach(B, P0, "L", np.array([hx + 0.0, 1.32, hz + 0.50]), limits=L)
Pt = mount.strap_wrist(B, Pt, "L", L)
Pt["name"] = "test: aspis on the forearm"
Pt["props"] = {"aspis": "LeftForeArm_d"}
cases.append(("forearm_mount_test", Pt))
k = 0
for name, P in cases:
    g = pose_rig(P)
    pr = P.get("props", {})
    held = {"gladius": str(pr.get("gladius", "")) == "RightHand", "scutum": str(pr.get("scutum", "")) == "LeftHand"}
    for it, o in prop_obj.items():
        show(o, held[it])
        if held[it]:
            seat(o, g[B.names[gp.ITEMS[it]["socket"]]], gp.prop_xf(it, *aabb[it]))
    has_pila = "pila" in pr and "none" not in str(pr.get("pila"))
    for i, o in enumerate(pil):
        show(o, has_pila)
        if has_pila:
            G = g[B.names["RightHand"]]
            grip = np.asarray(gp.HAND, float)
            off = np.eye(4)
            off[:3, 3] = grip + np.array([0.0, 0.0, 0.025 * (i - 0.5)])
            seat(o, G, off)
    show(disc, name == "forearm_mount_test")
    if name == "forearm_mount_test":
        ent, _ = mount.forearm_entry(B, P, "L", limits=L)
        pts = mount.disc_points(ent["len"])
        seat(disc, g[B.names[ent["socket"]]], gp.prop_xf(ent, pts.min(0), pts.max(0)))
    h = g[B.names["Hips"]][:3, 3]
    for tag, off in VIEWS:
        tgt.location = Vector((h[0], -h[2], 0.9))
        cam.location = Vector((h[0], -h[2], 0)) + off
        k += 1
        sc.render.filepath = os.path.join(root, f"{k:04d}.png")
        bpy.ops.render.render(write_still=True)
    print("POSE", name)
cols = len(cases)
# order: per pose q34, side -> a 2-row sheet: row 1 q34, row 2 side
for r_, tag in enumerate(("q34", "side")):
    d = os.path.join(root, tag)
    os.makedirs(d, exist_ok=True)
    for i in range(cols):
        shutil.copyfile(os.path.join(root, f"{2 * i + 1 + r_:04d}.png"), os.path.join(d, f"{i + 1:04d}.png"))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "1", "-i", os.path.join(d, "%04d.png"),
                    "-vf", f"scale=320:-1,tile={cols}x1", "-frames:v", "1", os.path.join(root, f"row_{tag}.png")], check=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", os.path.join(root, "row_q34.png"), "-i", os.path.join(root, "row_side.png"),
                "-filter_complex", "vstack", "-frames:v", "1", OUT], check=True)
print("SHEET", OUT, [n for n, _ in cases])
