# Cascadeur Lite — plan after 0.44 (item 9 + the hastatus state set)

Inputs: `hastatus_anim_pack/reference/reco_guard_ref/` (reen_guard_k, reen_thrust, reen_punch,
`cascadeur_lite_spec_042.md` item 9, `cascadeur_lite_spec_hastatus_states.md`). 0.44 already did 9.6
(the game check at export, failing clips saved as `*.FAILED.glb`) and took `reen_guard_k` as the shared guard.

Each version ends with clips in `hastatus_anim_pack/` that pass the game check, plus PNG storyboards. The order
puts first what shows in the game soonest.

| Ver | What | What you see first |
|---|---|---|
| 0.45 | **Pose library as data.** `poses/roman/*.json`: named poses with source (reen_guard_k, Polybius/Vegetius notes) and a per-culture carriage (stance width, lean, shield mount: fist / forearm porpax). Clips start/end on a named pose, the tool blends to it and checks the seam. | Strikes, impact, death all start and end on `reen_guard_k` (already in 0.44) and the tool refuses a clip whose ends are off the named pose. |
| 0.46 | **Relaxed state + sheathed sword.** `relaxed_idle` (3–4 variants, desynced), `relaxed_shout`, `march_walk`, `march_run`, each empty hand and `_pila`. Scabbard bones from `march_stop_draw`. | A cohort standing easy that does not move in sync. |
| 0.47 | **draw_sword / sheathe** ending exactly on the guard; events `sheathed_hilt_hide`, `gladius_show` as fractions in `extras.events`. | The switch relaxed → combat in the game. |
| 0.48 | **Pilum set.** New prop `pilum` (props.gd table), `pila_ready`, `pila_throw` (release event), `pila_take2`, one-pilum variant. | The volley before contact. |
| 0.49 | **Charge contact, paired (state 3b).** `charge_impact_att` / `_def` / `_def_heavy`, `shield_push`; contact solved shield face to shield face, `sync_meta`. Neighbour-clearance check (0.9–1 m frontage) added to the game check (9.3). | The weakest part of the game now: the line meeting the line. |
| 0.50 | **Strikes and reactions on the shared guard, as exchanges (9.2, 9.4).** thrust over/around the shield (timing from reen_thrust), umbo punch (reen_punch), short slash; reactions by place (shield/helmet/torso/leg) and force (light/heavy). Paired bash → stab, rim parry. | Fights read from the RTS camera. |
| 0.51 | **Fatigue and tempo (9.5)** as one parameter on any technique: lower guard, slower recovery. | The same set fresh and tired. |
| 0.52 | **Other cultures (9.1 rest, item 8).** Hoplite doru + hoplon on the forearm, Gaul longsword, Iberian falcata, Punic/Libyan spear; then bow, sling. | First non-Roman unit. |

Item 8 (estimate): each new weapon family is a prop entry + carriage pose + 4–6 clips; about one version each,
the forearm-strapped shield (porpax) needs a new hand/forearm mount in the solver first (part of 0.45).
Civilians, workers and riders are a separate track after 0.52 (riders need a second skeleton).
