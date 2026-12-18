# Cascadeur Lite — fixes for game-ready clips (after the 0.42 hastatus review, 18 Dec)

Context: the hastatus combat set (`hastatus_anim_pack/`, commit 69a148c) was checked against the game
(Rome vs Carthage, Godot, VAT crowds). Skeleton is a perfect match (studio pack rig == `game_body/body.glb`
rest pose, 0 diff), so clips drop onto the game rig by bone name. These are what blocks them from the game,
in priority order. Measurements are on `body.glb` skinned like `VatBake`.

## 1. Props: seat them by the game's rule, not by your own prop copies (blocker)
`grip_game` is the seat of your rescaled copies (gladius shortened to 0.633 m, other centre). The game places
props ONE way for all clips (`scripts/props.gd`), so with it your shield lies flat (axis 81° off) and the sword
points up (32° off). Please animate the hands so that the game's placement is correct:

- Prop model: stands upright in its file, bottom at y = 0. Scaled uniformly so its height = `len`
  (except `thick` items). Grip point `c` = (centre X, `aabb.y + h*grip`, centre Z).
- In hand-bone axes (glTF, Mixamo hand: Y → fingers, X → thumb side): `xf = T(at) * Basis(cx,cy,cz) * S(scale) * T(-c)`.
- `at` = HAND = (0.04, 0.08, 0.03) m.
- gladius: `prop_01_LOD0.glb`, socket RightHand, len 0.72, grip 0.83, axes BLADE_DOWN
  cx=(0,1,0) cy=(-1,0,0) cz=(0,0,1).
- scutum: `prop_02_LOD0.glb`, socket LeftHand, len 1.1, grip 0.5, axes SHIELD_HAND
  cx=(1,0,0) cy=(0,0,-1) cz=(0,1,0) (handle along socket X, face outward = socket Y, shield bottom = +Z).
- Other items (spear, falcata, longsword, thureos, iber_scutum, parma, hoplon, pilum, bow…): same formula,
  table `ITEMS` in `scripts/props.gd` — I can export it as JSON if you want one source of truth.
- Use the game prop models themselves (no rescaled copies). Then `grip_game` becomes a check
  (should equal the formula on every frame), not a per-clip value.

## 2. Ground by the foot sole (blocker)
Stance and strike clips sink: idle/guard 3.4 cm, rear toe up to 14 cm under in guard, slash, impact.
The game does not re-floor (only death). Floor = rest-pose sole height (-0.016 m in `body.glb` space for
`mh_roman_1`), measured on skinned sole vertices / toe+heel, not the ankle joint. Toe may lift, never go under.
Walk and run are fine.

Note (Vladimir, 18 Dec): the `bash` (shield punch) reads well — keep its motion as it is, only fix the feet
(rear foot under the floor) and the timing (~1 s, once). It is the model for the umbo punch.

## 3. Death: cut the tail
`death.glb` is 33 s: after frame 59 come ~940 frames where the body stands back up. VatBake squeezes the whole
animation into the clip length, so the fall becomes invisible. Export only the clip range (59 frames).
Also: wrist pops in death (many >90° per-frame jumps on the sword hand) and the shield standing on edge at the head.

## 4. One shared guard pose
`guard` and the first/last frame of `slash`, `thrust`, `bash`, `impact` differ by 13 cm at the neck → head jumps
when the game switches clips. All combat clips of a unit should start and end on the exact `guard` frame 0
(or on a pose shared by all of them). Head/neck: your strikes keep the head 9 cm lower and 7 cm forward
than your guard — over the game's neck/clavicle limits.

## 5. Timing: strikes ~1 s, once, not 2 s loops
Game strikes are one-shot ~1.0–1.15 s, contact at 0.30–0.33 of the clip. Yours are 2.1–2.2 s loops
(strike + return). Please: `once`, ~1.0 s total, contact frame ≈ 30–33 %, ends on the guard pose.
Run: in-place is fine; give the speed it was built for.

## 6. Export metadata (glTF `extras` on the animation)
Per clip: `seconds` (float), `once` (bool), `move` (m/s travel speed, 0 for in place), `release`
(fraction of the clip for impact/throw/release, or null), `label`. Animation name `male/<clip_id>`
(one animation per clip, or many per file — any order, by name). Bone channels in `body.glb` axes (as you
already do after `to_body_frames`). 30 fps.

## 7. Smaller things seen
- run: gladius goes into the right thigh in 8 of 10 frames (with game prop placement).
- impact: sword hilt into the chest 18 of 24 frames; bash: 15 of 31.
- wrist twist 117–173° on the sword hand in strikes (forearm twist should take most of it).
- `march_stop_draw` needs the scabbard bones in every `body.glb` and a show-sword event the game does not
  have yet — keep it, but it is not first in line.

## 8. Not in the tool yet (needed for "all animations through Cascadeur Lite")
Two-handed spear and round shield (hoplon), bow, sling, pilum throw, falcata, Gaulish longsword (point up),
women/children/elders (towns), workers, riders. Per-culture pose/template library.

## Acceptance (what we will run)
Our studio lint on the game rig (soldier profile) ≤ ~15 per clip, feet never under the floor,
prop-through-body < 1.5 cm except death, seam 0, death ≤ 3 s. Pilot order: death, idle, march_stop_draw,
then strikes once they are ~1 s.

## 9. Direction: historical combat reconstruction (Vladimir, 18 Dec)
The game's combat goes toward reenactment-grade fighting — that is the selling point, so the tool is where we
invest. Beyond fixes 1–8, in this order:
1. **Technique library as data, per culture.** Stances, guards, strikes, shield work as named techniques with
   sources (Polybius, Vegetius, reenactment practice): Roman scutum+gladius (shield-forward guard, umbo punch,
   thrust under/around the shield, low stance), Greek hoplite (overarm/underarm doru, hoplon on the shoulder),
   Gaul longsword (cut, wide guard), Iberian falcata, Punic/Libyan spear. One template → many clips.
2. **Exchanges, not single moves.** Paired attack–defence pairs with real contact: bash → stab, bind and shove,
   parry with the shield rim, thrust stopped by the board, shield-to-shield push. Contact solved (blade/umbo
   touches the board or body at the contact frame, no pass-through), both clips exported with `sync_meta` like
   `paired_finisher`. Non-lethal ones are the core; finishers are the rare case.
3. **Formation-aware motion.** Moves must fit a tight line (~0.9–1 m frontage): no wide swings into the
   neighbour, strikes between shields, step-in / step-back to the line. A "neighbour clearance" check in the tool.
4. **Impact reactions by place and force.** Hit on the shield / helmet / torso / leg, light / heavy:
   recoil, stagger, knee, fall — readable from the RTS camera (35–70 m), not cinematic.
5. **Fatigue and tempo.** The same technique fresh vs tired (lower guard, slower recovery) as a parameter.
6. **Game check inside the tool.** Run the acceptance checks (floor, props by `props.gd`, lint limits, seam,
   length, contact frame) at export and refuse/flag a clip that fails, so nothing broken reaches the pack.
