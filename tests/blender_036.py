"""0.36: Take in hand. The hastatus march (walk shield_carry="side", props=True) on the pack's
body: the old way (scutum parented to the lagging CL_shield empty) lets the handle wander off
the fist; api.grab(follow="object") keeps the handle in the fist on every frame while the
wrist turns with the shield's lag (within wrist_limit), a sword grabbed for a frame range is
baked, release gives back the motion / the keys from before. The glTF export has the shield
under the hand joint. Body: hastatus_anim_pack/clips_glb/body_vat_safe.glb (or argv[-1]).
Run: blender -b -P tests/blender_036.py   (or python with the bpy module)."""
import sys, os, math, json, tempfile
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, ".."))
import bpy, bmesh, numpy as np
from mathutils import Vector, Matrix
import cascadeur_lite as cl
from cascadeur_lite import api, grip

bpy.ops.wm.read_factory_settings(use_empty=True)
try:
    cl.register()
except ValueError:
    pass
sc = bpy.context.scene
sc.render.fps = 30
body = os.path.join(here, "..", "hastatus_anim_pack", "clips_glb", "body_vat_safe.glb")
if len(sys.argv) > 1 and sys.argv[-1].endswith(".glb"):
    body = sys.argv[-1]
bpy.ops.import_scene.gltf(filepath=body)
arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
if arm.animation_data:
    arm.animation_data.action = None


def scutum_proxy(name="scutum"):
    """A curved oval-cornered board 0.66 x 1.10 m with a boss in front and a bar behind it
    (the real one is the game's prop_02_LOD0.glb). Front = -Y, top = +Z, origin in the middle of the bar."""
    bm = bmesh.new()
    W, H, R, T = 0.66, 1.10, 0.55, 0.012
    nx, nz = 16, 22
    grid = {}
    for side, dy in (("f", 0.0), ("b", T)):
        for i in range(nx + 1):
            for j in range(nz + 1):
                x = -W / 2 + W * i / nx
                z = -H / 2 + H * j / nz
                y = (R - math.sqrt(R * R - x * x)) + dy                  # edges curl back (+Y), centre at front
                grid[side, i, j] = bm.verts.new((x, y, z))
    for side in ("f", "b"):
        for i in range(nx):
            for j in range(nz):
                v = [grid[side, i, j], grid[side, i + 1, j], grid[side, i + 1, j + 1], grid[side, i, j + 1]]
                bm.faces.new(v if side == "b" else v[::-1])
    # boss: a little dome in front of the centre
    bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=6, radius=0.09,
                              matrix=Matrix.Translation((0, -0.0, 0)) @ Matrix.Scale(0.5, 4, (0, 1, 0)))
    # bar behind the boss, across the width (X)
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0, T + 0.04, 0)) @
                          Matrix.Diagonal((0.16, 0.016, 0.016, 1.0)))
    bmesh.ops.translate(bm, verts=bm.verts, vec=(0, -(T + 0.04), 0))  # origin on the bar,
    me = bpy.data.meshes.new(name)                                              # as the pack's script
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)
    return ob


def gladius_proxy(name="gladius"):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0, 0, 0.30)) @ Matrix.Diagonal((0.05, 0.008, 0.55, 1)))
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0, 0, -0.06)) @ Matrix.Diagonal((0.03, 0.03, 0.14, 1)))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)
    return ob


def bar_world(ob):
    """The bar's centre (known on the proxy), world."""
    return ob.matrix_world @ Vector((0, 0.0, 0))


def track(ob, point, frames, side="L"):
    hand = grip.hand_bone(arm, side)
    d = []
    for f in frames:
        sc.frame_set(f)
        P, _ = grip.fist(arm, hand, side)
        d.append((point(ob) - P).length * 1000.0)
    return np.array(d)


MARCH_KIT = [{"kg": 6.5, "where": "torso"}, {"kg": 2.0, "where": "head"}, {"kg": 6.5, "where": "hand_L"},
             {"kg": 1.8, "where": "belt"}, {"kg": 1.5, "where": "feet"}]      # the pack's own kit
res = api.walk(arm.name, in_place=True, cycles=1, cycle_s=0.98, step_m=0.66, load=MARCH_KIT,
               overlap=0.45, props=True, fist=0.0,
               live={"pelvis": 1.15, "trunk": 1.35, "arms": 1.15, "head": 1.0}, shield_carry="side")
a, b = res["doc"]["frame_range"]
sc.frame_start, sc.frame_end = a, b
api.hand_curl(arm.name, 0.92, frames=(a, b), sides="L")
frames = range(a, b + 1)
shield_empty = bpy.data.objects[res["props"]["shield"]]
sc_ob = scutum_proxy()
sc_ob.parent = shield_empty                       # the pack's build_hastatus_march.py way
sc_ob.location = (0.0, -0.018, -0.045)
old = track(sc_ob, bar_world, frames)
print("OLD (parent to CL_shield): bar to fist mm  min %.1f  max %.1f  jump/frame max %.1f"
      % (old.min(), old.max(), np.abs(np.diff(old)).max()))

# the shield's lagging world motion as it was, to compare the turn the hand now makes
lag = {}
for f in frames:
    sc.frame_set(f)
    lag[f] = sc_ob.matrix_world.to_quaternion()
sc.frame_set(a)
out = api.grab(sc_ob.name, armature=arm.name, side="L", follow="object")
print("GRAB", json.dumps(out))
sc.frame_set(a)
G, ax = grip.handle(sc_ob, grip.fist(arm, out["bone"], "L")[0])
print("found handle vs bar mm", round((G - bar_world(sc_ob)).length * 1000, 1), "axis", [round(v, 2) for v in ax])
new = track(sc_ob, bar_world, frames)
hand = out["bone"]
turn = []                     # the lag's own turn (frame to frame a) against the held shield's
sc.frame_set(a)
qa = sc_ob.matrix_world.to_quaternion()
for f in frames:
    sc.frame_set(f)
    dn = qa.rotation_difference(sc_ob.matrix_world.to_quaternion())
    dl = lag[a].rotation_difference(lag[f])
    turn.append(math.degrees(dn.rotation_difference(dl).angle))
turn = np.array(turn)
print("NEW (grab follow=object): bar to fist mm  min %.1f  max %.1f  jump/frame max %.2f;"
      " held shield's swing off the lagging one, deg max %.1f" % (new.min(), new.max(), np.abs(np.diff(new)).max(), turn.max()))
assert sc_ob.parent and sc_ob.parent.name == out["socket"], "not on the hand socket"
assert out["fist_err_mm"] < 1.0, out
assert np.ptp(new) < 1.0, "the handle slides in the fist"
assert new.max() < 5.0, "the bar is not in the fist (found handle too far from the proxy bar)"
assert out["wrist_deg_max"] <= 90.0

# glTF: the shield comes out under the hand joint
tmp = tempfile.mkdtemp()
gl = os.path.join(tmp, "walk_shield.glb")
bpy.ops.object.select_all(action="DESELECT")
for o in (arm, sc_ob, bpy.data.objects[out["socket"]]):
    o.select_set(True)
bpy.ops.export_scene.gltf(filepath=gl, use_selection=True, export_animations=True,
                          export_force_sampling=True)
import struct
with open(gl, "rb") as fh:
    fh.read(12)
    ln, _ = struct.unpack("<II", fh.read(8))
    js = json.loads(fh.read(ln))
nodes = js["nodes"]
idx = {n.get("name"): i for i, n in enumerate(nodes)}
parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
chain, i = [], idx.get(sc_ob.name)
while i is not None:
    chain.append(nodes[i]["name"])
    i = parent.get(i)
print("GLTF chain:", " <- ".join(chain))
assert hand in chain, "shield is not under the hand joint in the glTF"

# release: keep the motion -> a free object with keys, same place on every frame
before = {}
for f in frames:
    sc.frame_set(f)
    before[f] = sc_ob.matrix_world.copy()
api.release(sc_ob.name, keep="motion")
drift = 0.0
for f in frames:
    sc.frame_set(f)
    drift = max(drift, (sc_ob.matrix_world.translation - before[f].translation).length)
print("RELEASE motion: parent %s, drift mm %.3f" % (sc_ob.parent, drift * 1000))
assert sc_ob.parent is None and drift < 1e-3

# a sword grabbed for part of the clip (baked), right hand, then let go back to its keys
gd = gladius_proxy()
gd.location = (0.4, -0.3, 1.0)
gd.keyframe_insert("location", frame=a)
gd.location = (0.4, -0.3, 1.1)
gd.keyframe_insert("location", frame=b)
o2 = api.grab(gd.name, armature=arm.name, side="R", frames=(a + 5, a + 20), frame=a + 5)
print("GRAB sword", json.dumps(o2))
grip_pt = lambda o: o.matrix_world @ Vector((0, 0, -0.06))
d2 = track(gd, lambda o: o.matrix_world @ (Matrix(gd.matrix_world).inverted() @ gd.matrix_world) @ Vector(), range(a + 5, a + 21), "R")
assert o2["attach"] == "bake" and o2["fist_err_mm"] < 1.0, o2
api.release(gd.name, keep="original")
sc.frame_set(a)
assert (gd.matrix_world.translation - Vector((0.4, -0.3, 1.0))).length < 1e-4, "keys from before not back"
# blend_in: the first frame of the hold is still the prop's own pose, then it eases into the fist
sc.frame_set(a + 5)
own = gd.matrix_world.translation.copy()
o3 = api.grab(gd.name, armature=arm.name, side="R", frames=(a + 5, a + 20), frame=a + 20,
              follow="hand", curl=None, align=False, blend_in=6)
sc.frame_set(a + 5)
assert (gd.matrix_world.translation - own).length < 1e-4, "blend_in moved the first frame"
assert o3["fist_err_mm"] < 1.0, o3
api.release(gd.name, keep="original")
print("blend_in ok", o3["fist_err_mm"])
# the panel's buttons: select the prop and the armature, Take in hand, Let go
bpy.ops.object.select_all(action="DESELECT")
sc_ob.select_set(True)
arm.select_set(True)
bpy.context.view_layer.objects.active = arm
sc.frame_set(a)
assert bpy.ops.cascadeur_lite.grab(side="L", follow="object") == {"FINISHED"}
assert sc_ob.get("cl_grab") and sc_ob.parent.name == "CL_grip_scutum"
assert bpy.ops.cascadeur_lite.release(keep="original") == {"FINISHED"}
assert not sc_ob.get("cl_grab") and "CL_grip_scutum" not in bpy.data.objects
print("buttons ok")

if os.environ.get("CL_RENDER"):            # stills to look at: CL_RENDER=<dir>
    gd.hide_render = True
    sc_ob.parent = shield_empty
    sc_ob.matrix_parent_inverse.identity()
    sc_ob.location = (0.0, -0.018, -0.045)
    api.grab(sc_ob.name, armature=arm.name, side="L", follow="object")
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.render.resolution_x, sc.render.resolution_y = 640, 640
    for nm, loc in (("side", (2.6, -0.6, 1.2)), ("front", (0.6, -2.6, 1.2))):
        cam.location = loc
        d = Vector((0, 0, 1.05)) - cam.location
        cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        for f in (a, a + 8, a + 15):
            sc.frame_set(f)
            sc.render.filepath = os.path.join(os.environ["CL_RENDER"], f"grab_{nm}_{f:02d}.png")
            bpy.ops.render.render(write_still=True)
print("OK 0.36 grab")
