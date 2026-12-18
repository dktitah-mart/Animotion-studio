# Cascadeur Lite — hastatus clip set by unit state (Vladimir, 18 Dec)

The hastatus is the reference for ALL Roman units (principes, triarii, velites later reuse it with their own
gear). Carthaginians, Iberians, Gauls, Greeks come later with their own manners, gait and shield mounting
(Punic/Libyan aspis is strapped to the forearm — porpax + antilabe — not held in the fist).
All clips: fixes from `cascadeur_lite_spec_042.md` apply (game prop placement, sole on the floor, `once`/loop,
extras, one shared base pose per state, 30 fps, body.glb axes).

## State 1 — Relaxed (no enemy seen)
Sword SHEATHED (scabbard on the right hip, `Scabbard`/`SheathedHilt` bones as in `march_stop_draw`).
Right hand: two pila, or empty if the unit has none. Scutum in the left fist, carried at the side.
- `relaxed_idle` (loop, 4–6 s): standing easy, weight shifts, small fidgets (look around, roll the shoulders,
  adjust the shield). 3–4 variants so a cohort does not move in sync.
- `relaxed_shout` (once, ~1.5 s): calls out / laughs to a neighbour — head turn, free-hand gesture. Variants.
- `march_walk` (loop): the 0.42 `walk_march_inplace` style — purposeful, a bit aggressive, weight in the body,
  sword sheathed. Same with pila (`march_walk_pila`).
- `march_run` (loop): run with sword sheathed (+ `_pila` variant). Shield not swinging into the legs.

## State 2 — Pilum volley (enemy in range, ~15–20 m)
Historical: legionaries carried two pila in the right hand (reconstructions also show the spare held behind
the scutum or stuck in the ground). Game version:
- `pila_ready` (once): pass one pilum to the shield hand (held against the inside of the scutum), keep one in
  the right hand, raise to throwing position. Event `pilum_to_shield`.
- `pila_throw` (once, ~1.2 s): step, throw overarm. Event `release` (fraction of the clip).
- `pila_take2` (once): take the second pilum from the shield hand. Event `pilum_from_shield`.
- `pila_throw` again, then `draw_sword`.
- Variant with one pilum: skip the transfer.

## State 3 — Combat (whole army switches when any enemy is seen)
- `draw_sword` (once, ~1 s, from relaxed or after the throw): right hand to the hilt, sword out along the
  scabbard axis (as in `march_stop_draw` frames 77–118), ends EXACTLY on the reco guard pose. Events
  `sheathed_hilt_hide` / `gladius_show` at the grip frame.
- `guard` (loop): OUR reenactment guard — reproduce `reen_guard_k` from the reference pack
  (`reco_guard_ref/`: frames, GLB, storyboard, measurements). Match within ~3 cm on hands/feet/head and
  ~5° on shield face and blade. This pose is the base of every combat clip below.
- `combat_walk`, `combat_run` (loops): guard carriage, sword drawn.
- Strikes (once, ~1 s, start and end on guard): `thrust` (from behind the shield), `bash` (umbo punch),
  `slash` (rare, short cut, no big overhead swing in the line).
- Reactions (once): hit on shield / helmet / torso / leg, light and heavy; `death` variants (≤ 3 s, no tail).
- `sheathe` (once): back to relaxed when the fight is over (optional).

## State 3b — Charge contact, shield to shield (Vladimir: "weakest part of the game right now")
Front ranks of every shield unit, both sides. Paired, real contact (shield face to shield face at the
contact frame, no pass-through), exported with `sync_meta` like `paired_finisher`; each clip also works alone.
- `charge_impact_att` (once, ~1.2–1.5 s): from `combat_run` at charge speed: last strides, shield driven
  forward with the shoulder behind it (umbo first), body absorbs the stop (knees, torso compresses, head down
  behind the rim), one settling step, ends EXACTLY on `guard`. Event `contact`.
- `charge_impact_def` (once): braced in guard (weight forward, shoulder in the shield), takes the hit:
  slides back 10–25 cm, plants the rear foot, recovers to `guard`. Event `contact`.
- `charge_impact_def_heavy` (once): unbraced or out-massed: knocked back 1–2 steps, shield pushed into the
  body, near-stagger, recovers to `guard` (a falling variant can reuse the reactions).
- `shield_push` (loop or once, 1–2 s): shield-to-shield pressing after contact, both leaning in, short steps.
Same set later for spear/hoplite (shield on the forearm), Gauls, Iberians — with their own carriage.

## Game events the clips must carry (extras.events: name → fraction of the clip)
`gladius_show`, `sheathed_hilt_hide`, `pilum_to_shield`, `pilum_from_shield`, `release`, `contact`.
Prop states the game will switch on these: sword in hand / in scabbard; pila 2 / 1 / 0 in right hand;
pilum in shield hand.

## Order
1. `guard` matched to ours (reference pack).
2. `relaxed_idle` + `march_walk` + `march_run` with sheathed sword (empty hand and with pila).
3. `draw_sword` ending on guard.
4. Pilum set.
5. Charge contact set (3b).
6. Strikes and reactions on the shared guard.
Then: rest of the legion (principes/triarii gear), velites, archers/slingers; then Carthage and the others.
