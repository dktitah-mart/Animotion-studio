"""Cascadeur Lite: physics clean-up for character animation in Blender.

v0.1: centre of mass, contact detection, ballistic flight correction,
foot/hand locking with analytic IK baked to FK, static balance check,
and a light 6-point IK/FK control rig.
v0.2: Kimodo (NVIDIA SOMA skeleton) BVH import with its foot contacts.
v0.3: JSON format of 6 control points per key (export/import FK <-> JSON,
key resampling that keeps contacts and strike peaks), agent API (api.py).
v0.4.1: import of kimodo-moves GLB (SOMA77) and packed NPZ without contacts.
v0.5: animator's fixes: short gaps between steps are not flights, pivot foot lock
(heel-toe roll kept, soft IK, smooth exit), per-frame contact detection, contacts kept
on the armature (survive a rename), floor fix, export to Kimodo NPZ, rig keyed on every
frame and baked with exact IK, fall/step reaction fixes, examples and pose library in the zip.
v0.6: second animator report: step reaction one foot at a time and the victim straightens,
floor fix on the limb (knee/toe) instead of lifting the body, no physics arc that sinks the
feet, live rig = baked IK plus Spread edit, fall hands kept out of the torso, slow Kimodo
strikes raised to a typical speed, _d double bones, hip-joint/ankle retarget, rolling feet
in JSON "Every frame".
v0.7: third animator report: knee/elbow floor lift ramped over 3-4 frames (bend-plane twist),
run hops lower than physics left off the arc, whole fall forearm kept out of the torso, step
head limited to 15 deg from the chest, include_q stored relative to the rest pose (q_space),
key resampling compared with the slide-free motion (far fewer keys on ragdolls).
v0.8: fourth animator report: two-bone IK keeps each bone's own twist (no roll of the upper
arm/forearm when the floor fix turns the bend plane), fall arms rate-limited and smoothed out of
the body (no 30-90 deg shoulder snaps), step head rate-limited and the chest bone follows the
chest -> head line ("chest_follows_head"), Blender tests exit 0/1 by their result.
v0.9: fifth animator report: knee/elbow are pure hinges (axis learned from the rig's own
animation, kept in "cl_hinge"; the bend plane is set by the thigh/upper arm roll), the
foot/hand rides with the shin/forearm in the floor fix, a hanging straight arm the hit does
not touch keeps its shape in a step ("hold_limbs"), Fix report gives the bend plane turn.
v0.10: sixth animator report: IK eases the bend plane onto the hinge and a part-weighted
lock blends each bone's rotation (no clicks at contact release), a gap between two contacts
slides the correction over, the locked foot keeps its heading by world twist, the floor
turns a foot about the knee hinge, a hand comes onto its contact over the full fade, feet
let go over a few frames when the body reaches the ground, and in a fall reaction the
hips follow the torso ("follow_torso") with the feet keeping their angle to the shin.
v0.11: seventh animator report: the knee/elbow floor turn is solved exactly, shrinks as the
limb straightens and keeps one side; the floor lift is smoothed over a few frames and feet
and hands near the floor go up with it by a share; in a fall reaction the arms stop short
of full reach ("soft_arms") and the planned elbow angle is rate-limited; a locked foot's
ankle stays near its source angle.
v0.11.1: the knee floor turn in a fall is eased in over about 0.1 s instead of one frame, and
the locked-foot ankle limit applies only when the lock bends the ankle further from rest.
v0.12: an elbow floor turn keeps the side it took the frame before, and the arm's bend
direction turns at most about 30 degrees a frame; hit reaction mode "add": a flinch on top of
the victim's own motion, keys changed only from the hit on (frames before it stay exact).
v0.13: shield and block presets on top of the victim's own motion (hit_preset), a step back
with the feet replanted, batch runs from the command line (tools/batch.py), fit_pair and
turn_fall for paired scenes; Kimodo contacts dropped where the foot is clearly up.
v0.14: a fall keeps the feet on their own sides (the legs crossed mid-fall), fit_pair points
on objects, empties and mesh edges with a surface radius (add_point), the clavicle closes a
shorter arm's gap on retarget, batch leaves before the bpy module's teardown.
v0.15: phased strikes (thrust, cut, shield bash) with hand and head orient, look_at, a living
guard (combat_idle, both feet planted), a ragdoll landing at the end of a fall, a knee never
bends backwards, blade_block stops the blade on the shield.
v0.16: offline foot locking (lock_feet, "Lock feet"), combo stitching at the closest pose
(stitch), strike warping to another distance and angle (warp_strike, warp_variants); fix keys
every frame first (sparse keys made the hips shift add up).
v0.16.1: spine, neck and head map to the copy that carries the skin (MetaHuman Head_d), so
look-at and head orient move the visible head.
v0.17: relaxed walk cycle and breathing stances, seamless loops (core/gait.py, api.walk,
api.breathing_stance).
v0.18: carried load (core/load.py): kit masses change trunk lean, pelvis height, timing and
arm swing; Pandolf metabolic estimate drives the breathing rate (api.walk(load=...),
api.breathing_stance(load=..., exertion=...)).
v0.19: step-to-step variation over several cycles (make_walk(cycles, variation, seed)) with a
slow tempo drift and a seamless loop.
v0.20: secondary motion (core/secondary.py): spring follow-through on head, hands and chest,
scabbard pendulum and shield lag baked onto empties (api.bake_props).
v0.21: speed by the Froude number (make_walk(gait="walk"|"brisk"|"jog", speed=...)), a jog
with a flight phase above Fr 0.5; posture fix (chest over the pelvis, neck pitched forward).
v0.22: gait transitions (core/transitions.py, api.walk_transition): start, stop, walking turn.
v0.23: slopes and stairs (make_walk(slope=..., stairs="up"|"down")).
v0.24: the rig's own foot (no toe slide at push-off), transitions on slopes, stances that
spring in the knees with weight shifts (make_breath(spring=1.0)).
v0.25: heel-to-toe roll with the toes bending at push-off ("toe_roll"), more pelvis rise and
list in the walk, stance arms that move with the trunk.
v0.26: walking on a straightening standing leg (knee about 8 degrees at mid-stance): hips
level with the hip joints (rig hip_drop 0) and a pelvis up to 0.991 of the leg.
v0.27: walking arms swing further back than forward; the spine and neck keep the rig's rest
curve ("spine_rest"); the head nods and rolls a little with the step.
v0.27.1: the walking elbow never locks straight ("arm_bend_min"), the arm goes further back,
the chest turns more against the pelvis.
v0.28: stances, combat idle and strikes on raised hips with the rig's own spine curve (the
guard crouches, at ease the knees stay soft); stairs fixed; liveliness sliders ("live":
all, arms, trunk, pelvis, head) in the API, the panel, api.live_variants and
tools/live_grid.py; a new clip starts from the rest pose.
v0.28.1: ragdoll from the moment of the hit (ragdoll_fall blend= and pin=).
v0.29: return-to-guard clips (api.recover): from a strike's end to the guard, real steps,
       seamless joins at both ends, in place or forward (root motion).
v0.30: finishers from the stance: api.strike_from_stance (idle then strike, smooth hand and
       head turn at the join), shield_backhand strike, cuts react as slashes, guard_low
       pose, api.kneel (sink to the knees, feet planted), api.hold_weapon (the blade sticks
       in the victim's bone, then is pulled out).
v0.31: step="windup" for strikes: the front foot steps in with the wind-up and is planted
       before the strike fires; strike_from_stance keeps the stance's rear foot then.
v0.32: the unloaded walk checked against a side-on reference: longer step, stronger push,
       near-straight front knee at the strike, the swing foot passes low; with a kit only
       the straighter strike (battle 31 -> 15 deg).
v0.32.1: the swing knee folds to about 56 deg again (the foot drops only after that).
v0.32.2: the walk is back to 0.31 (it read livelier).
v0.33: the easy run (gait="jog"): hips higher (knee 32 deg on landing), elbows near 90, loose fists (api.hand_curl).
v0.34: combat_move: shield blocks, sword parries and hit reactions by direction, steps and turns in
       the line, each from the combat guard and back to it (core/defense.py, api.import_move).
v0.35: the combat moves come alive (live= sliders: weight onto the standing foot, the sink and
       spring after a blow, the breath it costs, hands and head lagging the trunk) and come in
       variants (variant=1, 2: own pace, delay and reach) so a line does not move as one man.
v0.36: Take in hand (grip.py, api.grab / api.release): the prop's handle goes into the fist and
       stays there (a shield by the bar behind the boss, a sword or pilum on its long axis), the
       fingers close; follow the prop: the wrist turns with a prop's own (lagging) motion. Let go
       keeps its motion as keys. walk(shield_carry="side"): the hastatus march (side carry).
v0.37: walk(style=...): neutral (as before), soldier_march, heavy_veteran, skirmisher, exhausted;
       shield_carry = auto | side | front | overhead (testudo); on a walk the standing knee always
       straightens at mid-stance (midstance_reach 0.988-0.992), the load leans the chest and
       dips the weight acceptance, a held shield bends the trunk at most 1.2 deg; the toes lift
       with the heel at push-off so the ball of the foot stays still on the floor.
v0.38: armed runs: walk(gait="combat_run") 3.4-3.8 m/s, lean 12-15 deg; gait="charge" 4.4-5.0 m/s,
       lean 18-22, arms = shield_ram | weapon_raised; weapon_carry = gladius_low | pilum_ready |
       spear_mid | unarmed; the shield is pressed to the body. walk_transition(kind="change",
       to={...}) between gaits, running turns on a radius, api.locomotion(frm, to): stand <->
       run, run -> stand with braking steps, walk <-> combat_run, combat_run -> charge; the edges
       equal the cycles' first frames. A loop's last frame is its first exactly.
v0.39: api.compose_clip(phases): a clip from 3-6 phases (core/compose.py): library poses
       ("guard", "march_halt", "current"), a hand on a socket or along an axis of a prop on the
       pelvis, "look", "orient", "chest_turn_deg", "snap", "step"; grips go in and out of the
       fists on their frames ("throw" flies on the hand's speed). Planted feet keep one turn,
       legs never lock straight, the last frame equals the last pose imported alone.
v0.40: api.slide_grip: a blade leaves its scabbard along the mouth's axis (the rail rides the
       hip) until the tip is clear, then eases into the clip's hand. api.two_hand_grip: the
       second fist on the shaft's axis on every frame (past the arm's reach the shaft slides
       through it); mode="bow_draw" pulls the string to the cheek and lets go.
v0.41: api.paired_finisher: one call builds a paired finisher from a template (chest impale,
       shield bash + throat thrust, hamstring slash + back thrust): fit_pair, the point through
       the target bone, hit-stop, kneel, hold_weapon, a straight pull along the wound (a rail
       in the victim's bone), ragdoll; writes attacker.glb, victim.glb and sync_meta.json.
v0.42: api.solve_clearance (clearance.py): the arms pushed out of their own shield, the blade
       out of the shield and the body, elbows and blade inside the rank's lane, feet untouched.
       api.tuck_under_cloth: VAT-safe pull of hidden skin under the tunic (positions only).
       api.preview_audit (preview.py): checkered floor, PNG storyboards from two cameras and
       speed lanes, audit.json (foot slip, floor, loop, knee, lane width, self clips).
v0.43: game pack check (gamepack.py, after the 0.42 hastatus review): the game's prop seat
       (scripts/props.gd ITEMS and its formula), body.glb skinning, joint limits
       (joint_limits.gd), and check_clip(): sole floor, props through the body (bone capsules),
       lint proxy, seam, length, contact/release, extras and name; set_meta() writes the glTF
       extras (seconds, once, move, release, label; name male/<clip_id>). Panel "Game check"
       runs it on an exported clip and refuses (marks) a failing one.
v0.44: walk(foot_strike="heel"|"mid"|"fore"): the run lands on the heel and rolls to the toes;
       strikes, impact and bash step instead of sliding and end where they started; the check
       refuses a clip where both feet hang more than 2 cm over the floor.
v0.45: pose library as data (poses.py, poses/<culture>/*.json): named poses with their source
       and a culture's carriage; clips start/end on a named pose (check_ends refuses a seam over
       3 cm). mount.py seats a shield on the fist or the forearm (porpax). The game check measures
       props against the skinned body.glb (not capsules). aim_item() points a held weapon at a
       target on one frame and eases the arm around it; twist_to_forearm() moves a wrist twist
       past its limit into the forearm. fallfix.py cleans a ragdoll death in game space (joint
       limits without wrap flips, the arm out of the chest, the shield and blade lifted off the
       ground by their arms, the body laid on the floor, the start on the guard); clear_props()
       swings the holding arm until a prop is out of the body.
v0.4: hit reaction from the impulse of an impact event (core/impact.py):
lean, balance step or fall from the capture point, with hit-stop.
"""
import importlib
import os

import bpy
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, IntProperty,
                       PointerProperty, StringProperty)
from bpy_extras.io_utils import ExportHelper, ImportHelper

from . import core, mapping, solver, rig, animio, kexport, grip, gamepack, api

for _m in (core.mass, core.contacts, core.flight, core.balance, core.kimodo,
           core.animjson, core, mapping, solver, rig, animio, kexport, grip, gamepack, api):
    importlib.reload(_m)

REPORT = "CascadeurLite_report"


class CL_Props(bpy.types.PropertyGroup):
    game_body: StringProperty(name="body.glb", subtype="FILE_PATH",
                              description="The game's body.glb (skin, rest pose and bone axes of the unit)")
    game_props_dir: StringProperty(name="Props", subtype="DIR_PATH",
                                   description="Folder with the game's prop models (prop_01_LOD0.glb ...)")
    game_guard: StringProperty(name="Guard clip", subtype="FILE_PATH",
                               description="The exported guard clip: combat clips must start and end on its frame 1")
    game_kind: EnumProperty(name="Kind", items=[("loop", "Loop", "idle, guard, run"),
                                                ("strike", "Strike", "once, ~1 s, contact at 30-33 %"),
                                                ("once", "Once", "impact and other one-shots"),
                                                ("death", "Death", "falls; the whole body above the floor")])
    game_mark_failed: BoolProperty(name="Mark failing clips", default=True,
                                   description="Rename a clip that fails to <name>.FAILED.glb so it does not reach the pack")
    body_mass: FloatProperty(name="Body mass, kg", default=80.0, min=20.0, max=200.0)
    weapon_mass: FloatProperty(name="Weapon, kg", default=0.0, min=0.0, max=20.0,
                               description="Sword, spear or pilum held in the weapon hand")
    weapon_hand: EnumProperty(name="Weapon hand", items=[("R", "Right", ""), ("L", "Left", "")])
    shield_mass: FloatProperty(name="Shield, kg", default=0.0, min=0.0, max=20.0,
                               description="Shield on the other forearm (a scutum is 6-10 kg)")
    gravity: FloatProperty(name="Gravity, m/s²", default=9.81, min=0.0, max=30.0)
    height_tol: FloatProperty(name="Contact height, m", default=0.03, min=0.0, max=0.3)
    speed_tol: FloatProperty(name="Contact speed, m/s", default=0.5, min=0.0, max=5.0)
    blend_frames: IntProperty(name="Push-off/landing blend", default=4, min=0, max=30)
    fade_frames: IntProperty(name="Lock fade", default=4, min=0, max=10,
                             description="Frames over which a foot lock eases in and out")
    min_air_frames: IntProperty(
        name="Min flight, frames", default=6, min=1, max=60,
        description="A gap in the foot contacts shorter than this is a step, not a jump")
    air_clearance: FloatProperty(
        name="Flight clearance, m", default=0.05, min=0.0, max=1.0,
        description="Both feet must rise this far above the floor for a gap to be a flight")
    fix_floor: BoolProperty(name="Nothing below floor", default=True,
                            description="Lift the body where a joint goes under the floor")
    floor_height: FloatProperty(name="Floor height, m", default=0.0, min=-10.0, max=10.0)
    use_hands: BoolProperty(name="Hands can be contacts", default=False,
                            description="Rolls, falls, push from the ground")
    lock_rotation: BoolProperty(name="Lock foot rotation", default=True)
    fix_flight: BoolProperty(name="Fix flight", default=True)
    fix_contacts: BoolProperty(name="Lock contacts", default=True)
    json_keys: EnumProperty(name="Keys", items=[
        ("auto", "Auto", "Pick keys: contacts, impacts and strike peaks first, then the biggest error"),
        ("action", "Action keys", "The frames that already have keys"),
        ("all", "Every frame", "One key per frame")], default="auto")
    json_n_keys: IntProperty(name="Number of keys", default=0, min=0, max=10000,
                             description="0 = as few as keep the error under the tolerance")
    json_tol: FloatProperty(name="Tolerance, m", default=0.01, min=0.001, max=0.5)
    json_frames: EnumProperty(name="Write", items=[
        ("keys", "Key frames", "FK keys only on the JSON key frames"),
        ("all", "Every frame", "Evaluate the JSON curves on every frame (contacts exact)")],
        default="all")
    hit_gain: FloatProperty(name="Hit strength", default=1.0, min=0.0, max=10.0,
                            description="Multiplier on the computed impulse (1 = physical estimate)")
    hit_speed: FloatProperty(name="Weapon speed", default=0.0, min=0.0, max=30.0,
                             description="Speed of the weapon at contact, m/s. 0 = from the "
                                         "animation (a very slow strike, as Kimodo gives, is "
                                         "raised to the strike kind's typical speed)")
    hit_mode: EnumProperty(name="Reaction", items=[
        ("auto", "Auto", "Sway, step or fall from the capture point"),
        ("sway", "Sway", "Stay on the feet"), ("step", "Step", "Recovery step"),
        ("fall", "Fall", "Knocked down"),
        ("add", "Flinch on top", "The victim keeps its own motion (a death or any clip of its "
                                 "own) and only flinches with the upper body from the hit on; "
                                 "frames before the hit are not touched")], default="auto")
    hit_victim: StringProperty(name="Victim", description="Armature that takes the hit")
    hit_kind: EnumProperty(name="Strike", items=[
        ("event", "From JSON", "Use the kind written in the impact event (thrust if none)"),
        ("thrust", "Thrust", ""), ("slash", "Slash", ""), ("blunt", "Blunt", ""),
        ("bash", "Shield bash", ""), ("kick", "Kick", ""), ("punch", "Punch", "")],
        default="event")
    hit_stop: IntProperty(name="Hit-stop, frames", default=-1, min=-1, max=30,
                          description="Frames both fighters freeze at the impact (-1 = from JSON)")
    hit_step: BoolProperty(name="Step back", default=False,
                           description="Flinch on top: also step back with both feet along the push")
    preset: EnumProperty(name="Preset", items=[
        ("shield_push_back", "Shield driven in, step back", "The shield is driven into the body, "
         "the arm folds, both feet step back"),
        ("parry_arm_out", "Parry, arm thrown out", "The blocking arm is thrown outward"),
        ("attacker_recoil", "Attacker bounces off", "The attacker bounces off the shield: the "
         "weapon arm is thrown back, a step back")], default="shield_push_back")
    preset_strength: FloatProperty(name="Strength", default=1.0, min=0.0, max=5.0)
    preset_yaw: FloatProperty(name="Direction, deg", default=0.0, min=-180.0, max=180.0,
                              description="Turn the push from straight back (+ to the left)")
    preset_side: EnumProperty(name="Arm", items=[("auto", "Preset's arm", ""), ("L", "Left", ""),
                                                ("R", "Right", "")], default="auto")
    preset_step: BoolProperty(name="Step", default=True, description="Step back (the presets "
                              "that have one); off: the feet stay as in the clip")
    # 0.28: liveliness sliders (core/live.py), used by Walk cycle, Breathing stance, Phased
    # strike and Living guard
    live_all: FloatProperty(name="Liveliness", default=1.0, min=0.0, max=2.0,
                            description="Scales all of the parts below (1 = the tuned default)")
    live_arms: FloatProperty(name="Arms", default=1.0, min=0.0, max=2.0,
                             description="Arm swing in the walk, hand drift in a stance, wind-up and follow-through of a strike")
    live_trunk: FloatProperty(name="Trunk", default=1.0, min=0.0, max=2.0,
                              description="Shoulders turning against the pelvis, the breath in the chest, the coil of a strike")
    live_pelvis: FloatProperty(name="Pelvis and legs", default=1.0, min=0.0, max=2.0,
                               description="Pelvis turn, list, sway and bob; the legs' spring in a stance")
    live_head: FloatProperty(name="Head", default=1.0, min=0.0, max=2.0,
                             description="Head nod and roll with the step, its drift in a stance")
    fall_yaw: FloatProperty(name="Turn fall, deg", default=30.0, min=-180.0, max=180.0,
                            description="Turn the fall line from the current frame (+ to the left)")
    use_contact_hints: BoolProperty(
        name="Use Kimodo foot contacts", default=True,
        description="If foot contacts were loaded from a Kimodo NPZ, use them instead of detection")


def _arm(context):
    ob = context.active_object
    if ob is None or ob.type != "ARMATURE":
        return None
    return ob


def _write_report(text):
    t = bpy.data.texts.get(REPORT) or bpy.data.texts.new(REPORT)
    t.clear()
    t.write(text)


def _load_npz_into(arm, path, first_frame, info=None):
    """Contacts from a Kimodo NPZ into the armature; None if the NPZ has none."""
    feet = core.kimodo.load_npz(path, info=info)
    if feet is None:
        return None
    solver.write_hints(arm, first_frame, feet, os.path.basename(path))
    return {k: len(core.contacts.intervals(v)) for k, v in feet.items()}


def _ensure_bvh_importer():
    if hasattr(bpy.ops.import_anim, "bvh"):
        return True
    try:
        import addon_utils
        addon_utils.enable("io_anim_bvh", default_set=True)
    except Exception:  # noqa: BLE001
        return False
    return hasattr(bpy.ops.import_anim, "bvh")


class CL_OT_import_kimodo(bpy.types.Operator, ImportHelper):
    bl_idname = "cascadeur_lite.import_kimodo"
    bl_label = "Import Kimodo BVH"
    bl_description = ("Import a Kimodo-SOMA BVH (centimetres, Y-up) at the right scale; "
                      "picks up foot contacts from an NPZ with the same name next to it")
    bl_options = {"REGISTER", "UNDO"}
    filename_ext = ".bvh"
    filter_glob: StringProperty(default="*.bvh", options={"HIDDEN"})
    use_npz: BoolProperty(name="Foot contacts from NPZ", default=True,
                          description="Look for <same name>.npz next to the BVH")

    def execute(self, context):
        if not _ensure_bvh_importer():
            self.report({"ERROR"}, "Blender's BVH importer (io_anim_bvh) is not enabled")
            return {"CANCELLED"}
        first = context.scene.frame_start
        bpy.ops.import_anim.bvh(filepath=self.filepath, global_scale=0.01, frame_start=first,
                                update_scene_fps=True, update_scene_duration=True,
                                axis_forward="-Z", axis_up="Y")
        arm = _arm(context)
        if arm is None:
            self.report({"ERROR"}, "BVH import gave no armature")
            return {"CANCELLED"}
        act = arm.animation_data.action if arm.animation_data else None
        if act is not None:   # the BVH importer never shortens the scene
            a, b = act.frame_range
            context.scene.frame_start, context.scene.frame_end = int(round(a)), int(round(b))
        names = [b.name for b in arm.data.bones]
        if mapping.detect_scheme(names) != "soma":
            self.report({"WARNING"}, "Not a SOMA skeleton; bones will be guessed by name")
        msg = f"Imported {arm.name}"
        npz = os.path.splitext(self.filepath)[0] + ".npz"
        if self.use_npz and os.path.isfile(npz):
            try:
                info = {}
                n = _load_npz_into(arm, npz, first, info)
                if n is not None:
                    msg += f"; foot contacts from {os.path.basename(npz)}: {n}"
                if info.get("warning"):
                    self.report({"WARNING"}, info["warning"])
            except (KeyError, ValueError, OSError) as e:
                self.report({"WARNING"}, f"NPZ skipped: {e}")
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class CL_OT_load_kimodo_npz(bpy.types.Operator, ImportHelper):
    bl_idname = "cascadeur_lite.load_kimodo_npz"
    bl_label = "Load Kimodo contacts (NPZ)"
    bl_description = "Use Kimodo's foot_contacts for the selected armature (frame 0 = action start)"
    bl_options = {"REGISTER", "UNDO"}
    filename_ext = ".npz"
    filter_glob: StringProperty(default="*.npz", options={"HIDDEN"})

    def execute(self, context):
        arm = _arm(context)
        if arm is None:
            self.report({"ERROR"}, "Select the armature")
            return {"CANCELLED"}
        act = arm.animation_data.action if arm.animation_data else None
        first = int(round(act.frame_range[0])) if act else context.scene.frame_start
        info = {}
        try:
            n = _load_npz_into(arm, self.filepath, first, info)
        except (KeyError, ValueError, OSError) as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        if info.get("warning"):
            self.report({"WARNING"}, info["warning"])
        if n is None:
            return {"CANCELLED"}
        self.report({"INFO"}, f"Foot contacts loaded: {n}")
        return {"FINISHED"}


class CL_OT_import_kimodo_glb(bpy.types.Operator, ImportHelper):
    bl_idname = "cascadeur_lite.import_kimodo_glb"
    bl_label = "Import Kimodo GLB"
    bl_description = ("Import a take from Kimodo moves / AssetFurnace (<run>.glb, SOMA77, 30 fps) "
                      "with foot contacts from <run>.npz next to it")
    bl_options = {"REGISTER", "UNDO"}
    filename_ext = ".glb"
    filter_glob: StringProperty(default="*.glb;*.gltf", options={"HIDDEN"})
    use_npz: BoolProperty(name="Foot contacts from NPZ", default=True,
                          description="Look for <same name>.npz next to the GLB")

    def execute(self, context):
        from . import api
        try:
            out = api.import_kimodo_glb(self.filepath, contacts=self.use_npz)
        except (ValueError, KeyError, OSError, RuntimeError) as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        for w in out["warnings"]:
            self.report({"WARNING"}, w)
        msg = f"Imported {out['armature']}, frames {out['frame_range'][0]}-{out['frame_range'][1]}"
        if out["contacts"]:
            msg += f"; foot contacts: {out['contacts']}"
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class CL_OT_analyze(bpy.types.Operator):
    bl_idname = "cascadeur_lite.analyze"
    bl_label = "Analyze"
    bl_description = "Find contacts, flights and balance problems; draw the CoM path"
    bl_options = {"REGISTER"}

    def execute(self, context):
        arm = _arm(context)
        if arm is None:
            self.report({"ERROR"}, "Select the armature")
            return {"CANCELLED"}
        m = mapping.get_map(arm, bpy.data.texts)
        miss = mapping.missing_for_solver(m)
        if miss:
            self.report({"ERROR"}, "Bones not found: " + ", ".join(miss) +
                        " (add them to text block cascadeur_lite_map.json)")
            return {"CANCELLED"}
        s = solver.Settings(context.scene)
        info = solver.analyze(context, arm, m, s)
        solver.draw_path("CL_CoM_before", info["com"], (1, 0.4, 0.1, 1))
        solver.draw_path("CL_CoM_physics", info["com"] + info["delta"], (0.1, 0.8, 1, 1))
        solver.put_markers(context.scene, info)
        text = solver.report_text(info)
        _write_report(text)
        self.report({"INFO"}, f"{len(info['flights'])} flights, "
                    f"{sum(len(core.contacts.intervals(c)) for c in info['contacts'].values())} contacts. "
                    f"See text block {REPORT}")
        return {"FINISHED"}


class CL_OT_fix(bpy.types.Operator):
    bl_idname = "cascadeur_lite.fix"
    bl_label = "Fix physics"
    bl_description = "Ballistic CoM in flight, locked feet on contacts. Writes FK keys"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _arm(context)
        if arm is None:
            self.report({"ERROR"}, "Select the armature")
            return {"CANCELLED"}
        m = mapping.get_map(arm, bpy.data.texts)
        miss = mapping.missing_for_solver(m)
        if miss:
            self.report({"ERROR"}, "Bones not found: " + ", ".join(miss))
            return {"CANCELLED"}
        if arm.animation_data and arm.animation_data.action:
            arm.animation_data.action = arm.animation_data.action.copy() \
                if context.scene.cascadeur_lite_keep_original else arm.animation_data.action
        s = solver.Settings(context.scene)
        info = solver.fix(context, arm, m, s)
        g_after, com_after, _ = solver.gravity_after(context, arm, m, s, info["flights"])
        solver.draw_path("CL_CoM_after", com_after, (0.2, 1, 0.3, 1))
        solver.put_markers(context.scene, info)
        _write_report(solver.report_text(info, g_after))
        self.report({"INFO"}, "Fixed. See text block " + REPORT)
        return {"FINISHED"}


class CL_OT_build_rig(bpy.types.Operator):
    bl_idname = "cascadeur_lite.build_rig"
    bl_label = "Build 6-point rig"
    bl_description = "Hand/foot controls with IK/FK switch; hips and chest stay FK"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _arm(context)
        if arm is None:
            self.report({"ERROR"}, "Select the armature")
            return {"CANCELLED"}
        made = rig.build(context, arm, mapping.get_map(arm, bpy.data.texts))
        self.report({"INFO"}, "Limbs: " + ", ".join(made))
        return {"FINISHED"}


class CL_OT_snap(bpy.types.Operator):
    bl_idname = "cascadeur_lite.snap"
    bl_label = "Snap"
    bl_options = {"REGISTER", "UNDO"}
    limb: EnumProperty(items=[(k, k, "") for k in mapping.LIMBS])
    direction: EnumProperty(items=[("TO_FK", "IK -> FK", ""), ("TO_IK", "FK -> IK", "")])

    def execute(self, context):
        arm = _arm(context)
        m = mapping.get_map(arm, bpy.data.texts)
        if self.direction == "TO_FK":
            rig.snap_fk_to_ik(context, arm, m, self.limb, key=True)
        else:
            rig.snap_ik_to_fk(context, arm, m, self.limb)
        return {"FINISHED"}


class CL_OT_spread_edit(bpy.types.Operator):
    bl_idname = "cascadeur_lite.spread_edit"
    bl_label = "Spread edit"
    bl_description = ("The selected controls were moved on this frame: move their keys on the "
                      "frames around with a smooth falloff instead of a one-frame jerk")
    bl_options = {"REGISTER", "UNDO"}
    radius: IntProperty(name="Falloff frames", default=6, min=1, max=60)

    def execute(self, context):
        obs = [o for o in context.selected_objects if o.name.startswith(rig.PREFIX)]
        if not obs:
            self.report({"ERROR"}, "Select a rig control (CL_ctrl_...) moved on this frame")
            return {"CANCELLED"}
        n = sum(rig.spread_edit(context, o, self.radius) for o in obs)
        for arm in rig._rig_arms(context.scene):
            rig.apply_live(context, arm)
        self.report({"INFO"}, f"Spread over {n} keys")
        return {"FINISHED"}


class CL_OT_bake(bpy.types.Operator):
    bl_idname = "cascadeur_lite.bake"
    bl_label = "Bake rig to FK"
    bl_description = "Bake IK limbs to FK keys over the scene range and remove the rig"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = _arm(context)
        sc = context.scene
        limbs = rig.bake_to_fk(context, arm, mapping.get_map(arm, bpy.data.texts),
                               sc.frame_start, sc.frame_end)
        self.report({"INFO"}, "Baked: " + ", ".join(limbs))
        return {"FINISHED"}


class CL_OT_export_json(bpy.types.Operator, ExportHelper):
    bl_idname = "cascadeur_lite.export_json"
    bl_label = "Export JSON"
    bl_description = "Write the 6 control points per key (hips, chest, hands, feet) with contacts"
    filename_ext = ".json"
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

    def execute(self, context):
        arm = _arm(context)
        if arm is None:
            self.report({"ERROR"}, "Select the armature")
            return {"CANCELLED"}
        p = context.scene.cascadeur_lite
        m = mapping.get_map(arm, bpy.data.texts)
        doc, info = animio.export_anim(context, arm, m, keys=p.json_keys,
                                       n_keys=p.json_n_keys or None,
                                       tol=None if p.json_n_keys else p.json_tol)
        core.animjson.dump(doc, self.filepath)
        msg = f"{info['keys']} keys written"
        if info.get("max_error_m") is not None:
            msg += f", max error {info['max_error_m'] * 100:.1f} cm"
        for w in info.get("warnings", []):
            self.report({"WARNING"}, w)
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class CL_OT_import_json(bpy.types.Operator, ImportHelper):
    bl_idname = "cascadeur_lite.import_json"
    bl_label = "Import JSON"
    bl_description = "Pose the armature from a Cascadeur Lite JSON (IK to the points, FK keys out)"
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

    def execute(self, context):
        arm = _arm(context)
        if arm is None:
            self.report({"ERROR"}, "Select the armature")
            return {"CANCELLED"}
        m = mapping.get_map(arm, bpy.data.texts)
        try:
            rep = animio.import_anim(context, arm, m, self.filepath,
                                     frames=context.scene.cascadeur_lite.json_frames)
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        for e, d in rep["unreached"].items():
            self.report({"WARNING"}, f"{e} out of reach by {d['m'] * 100:.0f} cm at frame {d['frame']}")
        self.report({"INFO"}, f"{rep['frames_written']} frames written")
        return {"FINISHED"}


class CL_OT_hit_reaction(bpy.types.Operator, ImportHelper):
    bl_idname = "cascadeur_lite.hit_reaction"
    bl_label = "Hit reaction from JSON"
    bl_description = ("Read the attacker JSON (impact event), compute the impulse and write the "
                      "victim's reaction: lean, step or fall, with hit-stop")
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

    def execute(self, context):
        from . import api
        p = context.scene.cascadeur_lite
        victim = p.hit_victim or (context.active_object.name if context.active_object else None)
        try:
            out = api.hit_reaction(self.filepath, victim=victim, gain=p.hit_gain, mode=p.hit_mode,
                                   speed=p.hit_speed or None,
                                   step="auto" if p.hit_mode == "add" and p.hit_step else None,
                                   kind=None if p.hit_kind == "event" else p.hit_kind,
                                   hitstop=None if p.hit_stop < 0 else p.hit_stop)
        except (ValueError, KeyError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        i = out["info"]
        self.report({"INFO"}, f"{i['mode']}: impulse {i['impulse_Ns']:.0f} N·s, "
                              f"dv {i['dv_ms']:.2f} m/s, lean {i['lean_peak_deg']:.0f}°")
        return {"FINISHED"}


class CL_OT_hit_preset(bpy.types.Operator):
    bl_idname = "cascadeur_lite.hit_preset"
    bl_label = "Apply on this frame"
    bl_description = ("A blow on the shield or block on top of the selected armature's own "
                      "clip, from the current frame: frames before it stay as they are")
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        from . import api
        p = context.scene.cascadeur_lite
        arm = _arm(context)
        if arm is None:
            self.report({"ERROR"}, "Select the armature")
            return {"CANCELLED"}
        try:
            out = api.hit_preset(p.preset, arm.name, frame=context.scene.frame_current,
                                 strength=p.preset_strength, yaw=p.preset_yaw,
                                 side=None if p.preset_side == "auto" else p.preset_side,
                                 step="preset" if p.preset_step else None)
        except (ValueError, KeyError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        i = out["info"]
        st = f", step {100 * i['step_m']:.0f} cm" if "step_m" in i else ""
        self.report({"INFO"}, f"{p.preset}: lean {i['lean_peak_deg']:.0f}°{st}")
        return {"FINISHED"}


class CL_OT_turn_fall(bpy.types.Operator):
    bl_idname = "cascadeur_lite.turn_fall"
    bl_label = "Turn fall line"
    bl_description = ("Turn the direction the clip falls by the angle, from the current frame; "
                      "planted feet stay put, frames before stay as they are")
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        from . import api
        p = context.scene.cascadeur_lite
        arm = _arm(context)
        if arm is None:
            self.report({"ERROR"}, "Select the armature")
            return {"CANCELLED"}
        try:
            out = api.turn_fall(arm.name, p.fall_yaw, frame=context.scene.frame_current)
        except (ValueError, KeyError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"fall turned {out['yaw_deg']:.0f}° from frame {out['frame']}")
        return {"FINISHED"}


class CL_OT_add_point(bpy.types.Operator):
    bl_idname = "cascadeur_lite.add_point"
    bl_label = "Add pair point"
    bl_description = ("An empty that follows the active bone (pose mode) or the right hand: move it "
                      "to the shield rim or the blade tip once, then use it in fit_pair as "
                      "{\"object\": name}")
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        from . import api
        arm = _arm(context)
        if arm is None:
            self.report({"ERROR"}, "Select the armature")
            return {"CANCELLED"}
        pb = context.active_pose_bone
        bone = pb.name if pb is not None and pb.id_data == arm else "hand_R"
        name = f"CL_point_{arm.name}_{bone.split(':')[-1]}"
        try:
            out = api.add_point(arm.name, name, bone=bone)
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"{out['object']} on {out['bone']}" + ("" if out["created"] else " (already there)"))
        return {"FINISHED"}


class CL_OT_blade_block(bpy.types.Operator):
    bl_idname = "cascadeur_lite.blade_block"
    bl_label = "Blade stops on shield"
    bl_description = ("0.15: select the weapon (parented to the attacker's hand bone) and the shield(s); "
                      "over the scene range the blade is kept out of the shield: the weapon arm "
                      "goes back by IK where it would go through. Run it after the victim's reaction")
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        from . import api
        sel = [o for o in context.selected_objects if o.type == "MESH"]
        weapons = [o for o in sel if o.parent is not None and o.parent.type == "ARMATURE"
                   and o.parent_type == "BONE"]
        act = context.active_object
        weapon = act if act in weapons else (weapons[0] if weapons else None)
        shields = [o.name for o in sel if o is not weapon and (weapon is None or o.parent != weapon.parent)]
        if weapon is None or not shields:
            self.report({"ERROR"}, "Select the weapon (on the hand bone) and the shield")
            return {"CANCELLED"}
        props = context.scene.cascadeur_lite
        try:
            out = api.blade_block(weapon.parent.name, weapon.name, shields,
                                  side=props.weapon_hand)
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if not out["contact_frames"]:
            self.report({"INFO"}, "The blade never reaches the shield")
        else:
            self.report({"INFO"}, f"Contact {out['contact_frames'][0]}-{out['contact_frames'][-1]}, "
                        f"up to {out['max_depth_cm']} cm through before, "
                        + ("all out now" if not out["unsolved"] else f"still through on {out['unsolved']}"))
        return {"FINISHED"}


def _grab_targets(context):
    """(armature, props): the selected (or only) armature and the other selected objects."""
    sel = list(context.selected_objects)
    act = context.active_object
    arms = [o for o in sel if o.type == "ARMATURE"]
    arm = act if act is not None and act.type == "ARMATURE" else (arms[0] if arms else None)
    if arm is None:
        all_arms = [o for o in context.scene.objects if o.type == "ARMATURE"]
        arm = all_arms[0] if len(all_arms) == 1 else None
    props = [o for o in sel if o.type != "ARMATURE"]
    return arm, props


class CL_OT_grab(bpy.types.Operator):
    bl_idname = "cascadeur_lite.grab"
    bl_label = "Take in hand"
    bl_description = ("0.36: select the prop (shield, sword, pilum) and the armature: the handle goes "
                      "into the fist and stays there over the scene range, the fingers close. A shield "
                      "is held by the bar behind the boss, a long prop on its axis where the hand is")
    bl_options = {"REGISTER", "UNDO"}
    side: EnumProperty(name="Hand", items=[("L", "Left", ""), ("R", "Right", "")], default="L")
    grip: EnumProperty(name="Handle", items=[
        ("auto", "Find", "Shield: the bar behind the boss; sword, pilum: the long axis"),
        ("cursor", "3D cursor", "The handle is at the 3D cursor"),
        ("origin", "Origin", "The handle is at the object's origin")], default="auto")
    follow: EnumProperty(name="Turn", items=[
        ("hand", "With the hand", "The prop rides the hand as it sits on this frame"),
        ("object", "Keep the prop's motion", "The prop's own keys (a baked lagging shield) turn "
         "the wrist, then it rides the hand")], default="hand")
    align: BoolProperty(name="Handle across the palm", default=True)
    curl: FloatProperty(name="Fist", default=0.92, min=0.0, max=1.0)
    wrist_limit: FloatProperty(name="Wrist limit", default=45.0, min=0.0, max=90.0)

    @classmethod
    def poll(cls, context):
        arm, props = _grab_targets(context)
        return arm is not None and bool(props)

    def execute(self, context):
        from . import api
        arm, props = _grab_targets(context)
        done = []
        for ob in props:
            try:
                out = api.grab(ob.name, armature=arm.name, side=self.side, grip=self.grip,
                               follow=self.follow, align=self.align, curl=self.curl,
                               wrist_limit=self.wrist_limit)
            except ValueError as exc:
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
            done.append(f"{out['object']} in {out['bone']} (off by {out['fist_err_mm']} mm"
                        + (f", wrist up to {out['wrist_deg_max']} deg" if self.follow == "object" else "")
                        + ")")
        self.report({"INFO"}, "; ".join(done))
        return {"FINISHED"}


class CL_OT_release(bpy.types.Operator):
    bl_idname = "cascadeur_lite.release"
    bl_label = "Let go"
    bl_description = "0.36: the selected held props leave the hand"
    bl_options = {"REGISTER", "UNDO"}
    keep: EnumProperty(name="Keep", items=[
        ("motion", "Its motion", "Keys the prop's world motion on every frame of the scene range"),
        ("original", "Keys from before", "The keys it had before Take in hand"),
        ("frame", "This frame", "Stays where it is now, no keys")], default="motion")

    @classmethod
    def poll(cls, context):
        return any(o.get("cl_grab") for o in context.selected_objects)

    def execute(self, context):
        from . import api
        n = 0
        for ob in [o for o in context.selected_objects if o.get("cl_grab")]:
            api.release(ob.name, keep=self.keep)
            n += 1
        self.report({"INFO"}, f"{n} let go")
        return {"FINISHED"}


def _other_armature(context):
    return next((o for o in context.selected_objects
                 if o.type == "ARMATURE" and o is not context.active_object), None)


class CL_OT_look_at(bpy.types.Operator):
    bl_idname = "cascadeur_lite.look_at"
    bl_label = "Look at"
    bl_description = ("0.15: the active armature's head follows the other selected armature's head "
                      "(or the 3D cursor) over the scene range, with a lag and the neck's limits")
    bl_options = {"REGISTER", "UNDO"}
    delay: bpy.props.FloatProperty(name="Lag (frames)", default=3.0, min=0.0, max=12.0)

    @classmethod
    def poll(cls, context):
        return context.active_object is not None and context.active_object.type == "ARMATURE"

    def execute(self, context):
        from . import api
        o = _other_armature(context)
        tgt = (o.name + ":head") if o else list(context.scene.cursor.location)
        sc = context.scene
        out = api.look_at(tgt, armature=context.active_object.name,
                          frames=(sc.frame_start, sc.frame_end), delay=self.delay)
        self.report({"INFO"}, f"look keyed {out['frames']}, neck limit held on {len(out['clamped'])} frames")
        return {"FINISHED"}


def _live(context):
    p = context.scene.cascadeur_lite
    return {"all": p.live_all, "arms": p.live_arms, "trunk": p.live_trunk,
            "pelvis": p.live_pelvis, "head": p.live_head}


class CL_OT_walk(bpy.types.Operator):
    bl_idname = "cascadeur_lite.walk"
    bl_label = "Walk cycle"
    bl_description = ("0.28: a looping gait cycle on the active armature with the liveliness sliders "
                      "(api.walk): walk, brisk, jog, with a load, on a slope or stairs")
    bl_options = {"REGISTER", "UNDO"}
    gait: bpy.props.EnumProperty(name="Gait", items=(
        ("walk", "Walk", "Relaxed walk"), ("brisk", "Brisk", "Brisk walk"), ("jog", "Jog", "Easy jog"),
        ("combat_run", "Combat run", "Running in kit, 3.6 m/s"), ("charge", "Charge", "The charge, 4.7 m/s")))
    foot_strike: bpy.props.EnumProperty(name="Foot strike", items=(
        ("heel", "Heel", "0.44: the heel touches first, the foot lowers, rolls to the ball and pushes off the toes"),
        ("mid", "Mid-foot", "Lands nearly flat (the 0.43 run)"),
        ("fore", "Forefoot", "Lands on the ball, the heel lowers after")))
    load: bpy.props.EnumProperty(name="Load", items=(
        ("none", "None", "No kit"), ("battle", "Battle", "Armour, shield and pilum"),
        ("march", "March", "Armour and the pack on the pilum")))
    ground: bpy.props.EnumProperty(name="Ground", items=(
        ("flat", "Flat", ""), ("up12", "Slope up 12°", ""), ("down12", "Slope down 12°", ""),
        ("stairs_up", "Stairs up", ""), ("stairs_down", "Stairs down", "")))

    @classmethod
    def poll(cls, context):
        return context.active_object is not None and context.active_object.type == "ARMATURE"

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        from . import api
        kw = {"gait": self.gait, "live": _live(context), "foot_strike": self.foot_strike}
        if self.load != "none":
            kw["load"] = self.load
        kw.update({"up12": {"slope": 12.0}, "down12": {"slope": -12.0}, "stairs_up": {"stairs": "up"},
                   "stairs_down": {"stairs": "down"}}.get(self.ground, {}))
        try:
            out = api.walk(context.active_object.name, **kw)
        except (ValueError, KeyError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, out["note"] or "walk cycle")
        return {"FINISHED"}


class CL_OT_breathing_stance(bpy.types.Operator):
    bl_idname = "cascadeur_lite.breathing_stance"
    bl_label = "Breathing stance"
    bl_description = ("0.28: a looping stance that breathes, with the liveliness sliders "
                      "(api.breathing_stance): at ease or in guard")
    bl_options = {"REGISTER", "UNDO"}
    style: bpy.props.EnumProperty(name="Stance", items=(
        ("ease", "At ease", "Weight on the right leg, slow breath"),
        ("guard", "Guard", "Combat guard, fast breath")))
    seconds: bpy.props.FloatProperty(name="Loop, s", default=8.0, min=2.0, max=30.0)

    @classmethod
    def poll(cls, context):
        return context.active_object is not None and context.active_object.type == "ARMATURE"

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        from . import api
        out = api.breathing_stance(context.active_object.name, style=self.style, seconds=self.seconds,
                                   live=_live(context))
        self.report({"INFO"}, out["note"] or "breathing stance")
        return {"FINISHED"}


class CL_OT_combat_idle(bpy.types.Operator):
    bl_idname = "cascadeur_lite.combat_idle"
    bl_label = "Living guard"
    bl_description = ("0.15: a guard that breathes and shifts its weight, feet planted, over the scene "
                      "range; with a second armature selected (a phased strike on it), it answers the wind-up")
    bl_options = {"REGISTER", "UNDO"}
    react: bpy.props.EnumProperty(name="Answer", items=(
        ("shield", "Shield up", "Shield up and forward, weight back"),
        ("evade", "Evade", "Weight back and aside")))

    @classmethod
    def poll(cls, context):
        return context.active_object is not None and context.active_object.type == "ARMATURE"

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        from . import api
        sc = context.scene
        o = _other_armature(context)
        att = None
        if o is not None:
            try:
                att = api.export_json(armature=o.name, keys="all")["doc"]
            except Exception:
                att = None
        out = api.combat_idle(context.active_object.name, frames=(sc.frame_start, sc.frame_end),
                              attacker=att, react=self.react, live=_live(context))
        self.report({"INFO"}, out["note"])
        return {"FINISHED"}


class CL_OT_ragdoll_fall(bpy.types.Operator):
    bl_idname = "cascadeur_lite.ragdoll_fall"
    bl_label = "Ragdoll landing"
    bl_description = ("0.15: hand the end of the active armature's fall to physics: the animation sets "
                      "the path, rigid bodies do the landing, the result is keyed")
    bl_options = {"REGISTER", "UNDO"}
    auto: bpy.props.BoolProperty(name="Auto start", default=True,
                                 description="Start when the chest has dropped to about half its height; "
                                             "off: start at the current frame")
    settle: bpy.props.FloatProperty(name="Settle (s)", default=1.5, min=0.3, max=5.0)

    @classmethod
    def poll(cls, context):
        return context.active_object is not None and context.active_object.type == "ARMATURE"

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        from . import api
        try:
            out = api.ragdoll_fall(context.active_object.name,
                                   start="auto" if self.auto else context.scene.frame_current,
                                   settle=self.settle)
        except (ValueError, KeyError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"physics from frame {out['start']} to {out['end']}, still from {out['rest_frame']}")
        return {"FINISHED"}


class CL_OT_strike(bpy.types.Operator):
    bl_idname = "cascadeur_lite.strike"
    bl_label = "Phased strike"
    bl_description = ("0.15: build a strike by phases on the active armature from the current frame: "
                      "wind-up, pelvis -> chest -> shoulder -> hand, lunge, peak speed on contact, "
                      "follow-through, recovery. Fitted to the rig's own arm and shoulders")
    bl_options = {"REGISTER", "UNDO"}
    kind: bpy.props.EnumProperty(name="Strike", items=(
        ("thrust", "Thrust", "Gladius thrust from the shoulder with a lunge"),
        ("cut", "Cut", "Diagonal cut from over the right shoulder"),
        ("shield_bash", "Shield bash", "Drive with the shield arm and the whole body")))
    speed: bpy.props.FloatProperty(name="Speed", default=1.0, min=0.4, max=2.0)

    @classmethod
    def poll(cls, context):
        return context.active_object is not None and context.active_object.type == "ARMATURE"

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        from . import api
        try:
            out = api.strike(self.kind, frame=context.scene.frame_current,
                             armature=context.active_object.name, speed=self.speed,
                             live=_live(context))
        except (ValueError, KeyError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, out["note"])
        return {"FINISHED"}


class CL_OT_export_kimodo_npz(bpy.types.Operator, ExportHelper):
    bl_idname = "cascadeur_lite.export_kimodo_npz"
    bl_label = "Export Kimodo NPZ"
    bl_description = ("Write the scene range as a Kimodo NPZ (SOMA77: posed_joints, global_rot_mats, "
                      "local_rot_mats, root_positions, foot_contacts) to feed back into Kimodo")
    filename_ext = ".npz"
    filter_glob: StringProperty(default="*.npz", options={"HIDDEN"})

    def execute(self, context):
        from . import api
        arm = _arm(context)
        if arm is None:
            self.report({"ERROR"}, "Select the SOMA armature")
            return {"CANCELLED"}
        try:
            out = api.export_kimodo_npz(self.filepath, armature=arm.name)
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"{out['n_frames']} frames written, contacts "
                              f"L {out['contacts']['foot_L']} / R {out['contacts']['foot_R']} frames")
        return {"FINISHED"}


class CL_OT_lock_feet(bpy.types.Operator):
    bl_idname = "cascadeur_lite.lock_feet"
    bl_label = "Lock feet"
    bl_description = ("0.16: pin each standing foot to the floor for the scene range (no slide, "
                      "no foot in the air or under the floor); where the leg cannot reach, the "
                      "hips go down a little. Run before baking")
    bl_options = {"REGISTER", "UNDO"}
    reach: bpy.props.FloatProperty(name="Leg reach", default=0.965, min=0.85, max=1.0,
                                   description="Share of the full leg length a standing leg may use")

    @classmethod
    def poll(cls, context):
        return context.active_object is not None and context.active_object.type == "ARMATURE"

    def execute(self, context):
        from . import api
        try:
            out = api.lock_feet(context.active_object.name, reach=self.reach)
        except (ValueError, KeyError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        rd = out["reach_drop"]
        sl = max(out["slide_after_m"].values() or [0.0])
        self.report({"INFO"}, "Feet locked: slide left %.1f cm, hips down up to %.1f cm"
                    % (100 * sl, 100 * rd.get("max_m", 0.0)))
        return {"FINISHED"}


class CL_OT_game_check(bpy.types.Operator, ImportHelper):
    bl_idname = "cascadeur_lite.game_check"
    bl_label = "Check clip for the game"
    bl_description = ("The pack's acceptance check on an exported clip .glb: sole floor, props by the "
                      "game's formula not in the body, joint limits, seam, length, contact, extras")
    filename_ext = ".glb"
    filter_glob: StringProperty(default="*.glb", options={"HIDDEN"})

    def execute(self, context):
        p = context.scene.cascadeur_lite
        body = bpy.path.abspath(p.game_body)
        if not os.path.isfile(body):
            self.report({"ERROR"}, "Set body.glb in the Game check panel")
            return {"CANCELLED"}
        props = {}
        pdir = bpy.path.abspath(p.game_props_dir)
        for item, d in gamepack.ITEMS.items():
            f = os.path.join(pdir, d["file"]) if pdir else ""
            if f and os.path.isfile(f):
                props[item] = f
        guard = bpy.path.abspath(p.game_guard)
        rep = api.check_game_clip(self.filepath, body, p.game_kind, props=props,
                                  guard_glb=guard if os.path.isfile(guard) and p.game_kind in ("strike", "once") else None,
                                  mark_failed=p.game_mark_failed)
        import json
        _write_report(json.dumps(rep, indent=1, default=str))
        if rep["ok"]:
            self.report({"INFO"}, f"OK: {os.path.basename(self.filepath)} (see text block {REPORT})")
        else:
            self.report({"WARNING"}, f"FAILED: " + "; ".join(rep["fails"]))
        return {"FINISHED"}


class CL_PT_panel(bpy.types.Panel):
    bl_label = "Cascadeur Lite"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Cascadeur Lite"

    def draw(self, context):
        p = context.scene.cascadeur_lite
        col = self.layout.column()
        col.label(text="Kimodo")
        row = col.row(align=True)
        row.operator("cascadeur_lite.import_kimodo", text="Import BVH", icon="IMPORT")
        row.operator("cascadeur_lite.import_kimodo_glb", text="Import GLB", icon="IMPORT")
        row.operator("cascadeur_lite.load_kimodo_npz", text="Contacts NPZ", icon="SNAP_ON")
        col.operator("cascadeur_lite.export_kimodo_npz", text="Export NPZ", icon="EXPORT")
        col.prop(p, "use_contact_hints")
        col.separator()
        col.label(text="Body")
        col.prop(p, "body_mass")
        row = col.row(align=True)
        row.prop(p, "weapon_mass")
        row.prop(p, "weapon_hand", text="")
        col.prop(p, "shield_mass")
        col.separator()
        col.label(text="Contacts")
        col.prop(p, "height_tol")
        col.prop(p, "speed_tol")
        col.prop(p, "use_hands")
        col.prop(p, "lock_rotation")
        col.separator()
        col.label(text="Physics")
        col.prop(p, "gravity")
        col.prop(p, "blend_frames")
        col.prop(p, "fade_frames")
        col.prop(p, "fix_flight")
        col.prop(p, "fix_contacts")
        col.prop(p, "min_air_frames")
        col.prop(p, "air_clearance")
        row = col.row(align=True)
        row.prop(p, "fix_floor")
        row.prop(p, "floor_height", text="")
        col.prop(context.scene, "cascadeur_lite_keep_original")
        col.operator("cascadeur_lite.analyze", icon="VIEWZOOM")
        col.operator("cascadeur_lite.fix", icon="PHYSICS")
        col.operator("cascadeur_lite.lock_feet", icon="SNAP_FACE")
        col.separator()
        col.label(text="6-point rig (IK/FK)")
        col.operator("cascadeur_lite.build_rig", icon="CON_KINEMATIC")
        arm = _arm(context)
        if arm is not None:
            for limb in mapping.LIMBS:
                key = "cl_ik_" + limb
                if key in arm.keys():
                    row = col.row(align=True)
                    row.prop(arm, f'["{key}"]', text=limb, slider=True)
                    op = row.operator("cascadeur_lite.snap", text="", icon="IMPORT")
                    op.limb, op.direction = limb, "TO_FK"
                    op = row.operator("cascadeur_lite.snap", text="", icon="EXPORT")
                    op.limb, op.direction = limb, "TO_IK"
        col.operator("cascadeur_lite.spread_edit", icon="SMOOTHCURVE")
        col.operator("cascadeur_lite.bake", icon="REC")
        col.separator()
        col.label(text="JSON (agents, pose templates)")
        col.prop(p, "json_keys")
        if p.json_keys == "auto":
            row = col.row(align=True)
            row.prop(p, "json_n_keys")
            row.prop(p, "json_tol")
        col.operator("cascadeur_lite.export_json", icon="EXPORT")
        col.prop(p, "json_frames")
        col.operator("cascadeur_lite.import_json", icon="IMPORT")
        col.separator()
        col.label(text="Hit reaction (impulse)")
        col.prop_search(p, "hit_victim", context.scene, "objects")
        row = col.row(align=True)
        row.prop(p, "hit_gain")
        row.prop(p, "hit_mode", text="")
        row = col.row(align=True)
        row.prop(p, "hit_kind", text="")
        row.prop(p, "hit_stop")
        col.prop(p, "hit_speed")
        if p.hit_mode == "add":
            col.prop(p, "hit_step")
        col.operator("cascadeur_lite.hit_reaction", icon="FORCE_FORCE")
        col.separator()
        col.label(text="Shield and block (on top of the clip)")
        col.prop(p, "preset", text="")
        row = col.row(align=True)
        row.prop(p, "preset_strength")
        row.prop(p, "preset_yaw")
        row = col.row(align=True)
        row.prop(p, "preset_side", text="")
        row.prop(p, "preset_step")
        col.operator("cascadeur_lite.hit_preset", icon="MOD_PHYSICS")
        row = col.row(align=True)
        row.prop(p, "fall_yaw")
        row.operator("cascadeur_lite.turn_fall", text="", icon="DRIVER_ROTATIONAL_DIFFERENCE")
        col.operator("cascadeur_lite.add_point", icon="EMPTY_AXIS")
        col.operator("cascadeur_lite.blade_block", icon="MOD_PHYSICS")
        row = col.row(align=True)
        row.operator("cascadeur_lite.grab", icon="VIEW_PAN")
        row.operator("cascadeur_lite.release", text="", icon="X")
        col.separator()
        col.label(text="Liveliness (walk, stance, strike, guard)")
        col.prop(p, "live_all", slider=True)
        for n in ("live_arms", "live_trunk", "live_pelvis", "live_head"):
            col.prop(p, n, slider=True)
        row = col.row(align=True)
        row.operator("cascadeur_lite.walk", icon="MOD_DYNAMICPAINT")
        row.operator("cascadeur_lite.breathing_stance", icon="ARMATURE_DATA")
        col.operator("cascadeur_lite.strike", icon="FORCE_FORCE")
        col.operator("cascadeur_lite.combat_idle", icon="ARMATURE_DATA")
        col.operator("cascadeur_lite.look_at", icon="HIDE_OFF")
        col.operator("cascadeur_lite.ragdoll_fall", icon="PHYSICS")
        col.separator()
        col.label(text="Game check")
        col.prop(p, "game_body")
        col.prop(p, "game_props_dir")
        col.prop(p, "game_guard")
        row = col.row(align=True)
        row.prop(p, "game_kind", text="")
        row.prop(p, "game_mark_failed", text="", icon="ERROR")
        col.operator("cascadeur_lite.game_check", icon="CHECKMARK")


CLASSES = (CL_Props, CL_OT_import_kimodo, CL_OT_import_kimodo_glb, CL_OT_load_kimodo_npz, CL_OT_analyze, CL_OT_fix, CL_OT_build_rig, CL_OT_snap, CL_OT_spread_edit, CL_OT_bake, CL_OT_export_json, CL_OT_import_json, CL_OT_hit_reaction, CL_OT_hit_preset, CL_OT_turn_fall, CL_OT_add_point, CL_OT_blade_block, CL_OT_grab, CL_OT_release, CL_OT_walk, CL_OT_breathing_stance, CL_OT_strike, CL_OT_look_at, CL_OT_combat_idle, CL_OT_ragdoll_fall, CL_OT_lock_feet, CL_OT_export_kimodo_npz, CL_OT_game_check, CL_PT_panel)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.cascadeur_lite = PointerProperty(type=CL_Props)
    bpy.types.Scene.cascadeur_lite_keep_original = BoolProperty(
        name="Work on a copy of the action", default=True,
        description="Fix writes into a copy, the original action stays untouched")
    rig.register_handlers()


def unregister():
    rig.unregister_handlers()
    del bpy.types.Scene.cascadeur_lite_keep_original
    del bpy.types.Scene.cascadeur_lite
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
