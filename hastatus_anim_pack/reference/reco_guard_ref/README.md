# Reenactment guard reference (Rome vs Carthage, hastatus)

Our reenactment guard stance `reen_guard_k` and the two strikes used with it, exported from our studio pack
exactly as the game plays them. Use it to make Cascadeur Lite produce the same guard.

## Files

| File | What |
|---|---|
| `reen_guard_k.glb` | Skeleton of `game_body/body.glb` (same nodes, rest pose and skin, no mesh) + one animation `reen_guard_k`. 2.5 s loop, 76 frames at 30 fps. Imports straight into Blender, or drop the channels onto `body.glb`. |
| `reen_thrust.glb`, `reen_punch.glb` | Same, animations `reen_thrust` (short thrust over the shield, 1.05 s) and `reen_punch` (shield punch with the whole body, 0.95 s). Played once. The last frame repeats the clip end (clip lengths are not whole frames). |
| `*.json` | Same clips as frames: `names[k]` = bone, `frames[i][k]` = `{q:[x,y,z,w], p:[x,y,z], s}` local to the parent, 30 fps, all 58 rig nodes. `contact` (strikes) = hit moment as a fraction of the clip and where the blade tip / shield centre is then ([left, up, forward] m from the start hips). |
| `reen_guard_k_views.png` | Storyboard: front, his left, his right, back, 3/4 front-left at 0, 0.83, 1.67, 2.5 s. Body skinned like the game, gladius and scutum placed by `props.gd`. Red line = floor. |
| `reen_guard_k_hands.png` | Close-up of both hands (scutum grip, gladius grip), 4 angles, frame 0. |
| `measurements.json` | Numbers to match (below), the per-frame range over the loop, a 30 fps track of key points (hands, feet, toes, knees, elbows, head, hips, shield centre and normal, blade tip and direction), the rest-pose values, how far the strike start poses are from the guard, and the `props.gd` placement for both props. |

Space: glTF of `body.glb`. +Y up, the character faces +Z, +X is HIS LEFT. Metres, degrees. Yaw 0 = +Z, positive = toward his left.

## The guard in numbers (frame 0; loop range in `measurements.json`)

- Left foot forward. Feet 0.85 m apart sideways, 0.29 m front to back. Left toes turned out 20 deg, right toes in 10 deg.
- Knees bent: left (front) 43 deg, right 27 deg. Hips 0.879 m high, 9.6 cm below rest. Hips and chest square to the front (yaw -2 / 0 deg).
- Torso leans forward 13 deg (10-13 over the loop). Head joint 13 cm below rest; top of the helmet crest 1.89 m.
- Scutum: grip 0.92 m high, 0.40 m to his left and 0.48 m in front of the hips. Face turned 24 deg to his left (16-24 over the loop), top leans forward 11.5 deg. Top edge 1.46 m, bottom edge 0.38 m.
- Gladius: fist at the right hip (0.90 m high, 0.25 m right, 0.11 m in front), blade level and straight ahead (6 deg down, 1 deg yaw), tip 0.71 m in front.
- Soles on the floor (rest sole height -0.016 m; ours within 3 mm all loop).

## Prop placement (game `scripts/props.gd`)

`vertex_in_bone = at + Basis(axes) * scale(len / model_height) * (vertex - c)`, with
`c = (aabb centre x, aabb.min.y + model_height * grip, aabb centre z)`; then the bone's global transform (scale removed).
`axes` are the columns of the basis (where model X, Y, Z go in bone axes). Bone axes (Mixamo hand): Y to the fingers, X thumb side.

- gladius `prop_01_LOD0.glb` on `RightHand`: len 0.72, grip 0.83, axes `(0,1,0), (-1,0,0), (0,0,1)`, at `(0.04, 0.08, 0.03)`.
- scutum `prop_02_LOD0.glb` on `LeftHand`: len 1.1, grip 0.5, axes `(1,0,0), (0,0,-1), (0,1,0)`, at `(0.04, 0.08, 0.03)`.
  Handle in the fist: shield face normal = bone +Y, shield up = bone -Z.

This is not the `grip_game` from your pack: your prop copies are rescaled and turned differently (your scutum sits about 81 deg
off from ours). Match against the game rule above.

## Note on the strikes

`reen_thrust` and `reen_punch` start and end on our older keyframed stance (`reen_guard`), not on `reen_guard_k`: deeper
(hips 24 cm below rest), narrower (0.38 x 0.56 m), turned 20-24 deg to his right. The game blends from the guard into them.
A matched set from your side should start and end the strikes on your guard; the strike frames here are for timing,
reach and contact (`contact` in the JSON).

## Acceptance

Your guard, posed on `body.glb` with props placed by the rule above, compared to `reen_guard_k` (frame by frame, or at least
frames 0, 25, 50, 75):

1. Hands, feet (ankle and toe) and head joint within about 3 cm of ours.
2. Scutum face normal and gladius blade direction within about 5 deg.
3. Feet on the floor: soles at the rest sole height (-0.016 m) within about 1 cm, no sliding over the loop.
4. Our studio lint (game rig, soldier profile) about 15 or lower. Ours: guard 0, thrust 1.9, punch 0.
5. The loop closes: the last frame equals the first.
