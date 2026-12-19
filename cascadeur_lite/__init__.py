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

try:                                   # S1 (0.59): bpy is optional; the pure-NumPy modules import without it
    import bpy
except ImportError:
    bpy = None
HAS_BPY = bpy is not None

from . import core, mapping, gamepack, poses, fallfix, paired, mount  # noqa: E402  pure NumPy

if HAS_BPY:                            # the Blender add-on: classes, register(), unregister()
    import sys as _sys
    if __name__ + "._addon" in _sys.modules:       # hot reload in Blender re-reads the add-on
        importlib.reload(_sys.modules[__name__ + "._addon"])
    from ._addon import *  # noqa: F401,F403,E402
