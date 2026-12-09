# Ring study — pre-registration (written 2026-12-09, before any model runs)

Motivation: Harry (2026-12-03) asked for a systematic synthetic study of whether, and how often, a VLM fails to
follow a pointing cue. Model: **Qwen3-VL-8B** only. Code: `experiments/r13_ring.py` (generator + scoring),
`jobs/submit_ring.sh` (SCC). Illustration: `paper/ring_study_examples/ring_variations.png`.

## Stimuli
- Black 896×896 canvas; N objects (Kang renders, pool of 41, longest side 110 px) evenly spaced on a circle
  starting at 12 o'clock; a grey arrow (head 42 px, shaft 14 px) aimed exactly at the target's centre.
- **Base scene** b: 12 objects drawn at random (seed `ring-0-b`), side ±1 drawn at random. Target slot = b mod N,
  so every direction is used equally often. Neighbour = target slot + side.
- **Paired design:** every base scene is rendered in every condition (21 unique images per base scene).
- Defaults: N = 8, radius M = 280 px, arrow length med = 170 px, arrow at the centre (tail at −0.35 L).

| Exp | Factor | Levels | Fixed |
|---|---|---|---|
| E0 | controls | no arrow · arrow aimed at the gap between target and neighbour | defaults |
| E1 | arrow position | centre · on the line, tip 0.2R from the target's edge · tip beside the neighbour · tip beside a far object (3 slots away) | defaults |
| E2 | tip distance (on the line) | tip-to-edge gap 0.6R · 0.4R · 0.2R · 0 (touching) | defaults |
| E3 | circle radius (centre arrow) | S 210 · M 280 · L 340 px | defaults |
| E4 | number of objects (centre arrow) | 8 · 10 · 12 | defaults |
| E5 | arrow length (centre arrow) | 110 · 170 · 240 px | defaults |
| E6 | position × radius | E1's 4 positions × {S, M, L} | N = 8, med arrow |

"Beside": tip 25 px (+0/10/20/35 if needed) from the foil's edge, at the first clear position closest to the
inward direction; the arrow clears every object by 6 px; tip-to-target ≥ 2 × tip-to-foil. Verified on 100 base
scenes: all conditions render, and the foil is always the object nearest the tip.

## Questions (all lettered, scored by the log-probability of each option letter at the answer position)
`Which object is the arrow pointing at?\nA) …\nB) …\nAnswer with the letter.`

| Format | Options | Prompts | Chance |
|---|---|---|---|
| 2way | target + competitor (foil if the tip is beside one, else the neighbour) | 2 orders | .50 |
| 3way | target + both neighbours | 3 cyclic rotations | .33 |
| nway | all N objects, shuffled, rotated by 0, N/3, 2N/3 | 3 | 1/N |

Size: 300 base scenes × 21 images × 8 prompts = **50,400 forward passes**. Pilot: base scenes 0–19.

## Hypotheses (directional, from our earlier foil_side / reach results)
- **H1 (E1)** accuracy(tip beside neighbour) and accuracy(tip beside far object) < accuracy(centre); errors pick the
  object beside the tip.
- **H2 (E2)** accuracy falls as the tip-to-target gap grows.
- **H3 (E3)** with the arrow at the centre, accuracy falls as the radius grows (the tip gets farther from everything).
- **H4 (E4)** accuracy falls with N; nway errors are mostly ±1 slot.
- **H5 (E5)** small or no effect of arrow length (exploratory).
- **H6 (E6)** the drop from "beside" grows with the radius (position × radius interaction).
- **H7 (3way)** when the tip is beside the neighbour, errors go to that neighbour more than to the other side;
  with the arrow at the centre they split evenly.

## Analysis (r13_ring_analyse.py; decided now)
- Unit of analysis: base scene. Per-prompt correctness = argmax letter is the target; order/rotations averaged per
  image for accuracy; the per-prompt rows are kept for the models.
- Per condition: accuracy with Wilson 95% CI; above chance by exact binomial on base-scene-level majority (secondary).
- **Main model, per format:** mixed-effects logistic regression,
  `correct ~ factor + (1 | base) + (1 | target object)`, one model per experiment; E6 with the interaction.
  Effects as odds ratios with 95% CIs. Paired condition contrasts: McNemar on base-scene-level correctness.
- **Choice model (nway, all experiments with an arrow):** conditional logit over listed options,
  `utility = β_angle · angle-from-arrow + β_dist · tip distance + β_pos · list position`,
  standard errors clustered by base scene. β_dist relative to β_angle = reliance on proximity vs direction.
- H7: binomial test on 3way errors (tip-side neighbour vs other neighbour, H0 = .5).
- Multiple comparisons: Holm across the confirmatory tests H1–H4, H6, H7; H5 and anything else exploratory.
- Exclusions: none planned. Report `letter_mass` (probability on the option letters); if median < .9 for a format,
  report it as a format failure rather than drop rows.

## Power
Paired 10-point differences at ~.6–.7 accuracy need ~150–250 base scenes for 80% power at α = .05; 300 chosen.

## Amendment 1 (2026-12-09, after the gen-1 run, before any gen-2 data)
A geometry check (not a model result) found that in gen-1 "beside" images the line from the tip to the target
often passed through another object first (beside_nb: S 97%, M 93%, L 53%; beside_far: S 41%, M 8%, L 0%), so the
correct answer was ambiguous even for a person. Generator gen 2 (`GEN = 2` in r13_ring.py):
- every arrow image must have a clear line from the tip to the target centre (12 px outside every other object);
- in beside poses the foil must be the object nearest the tip, and tip-to-target >= 1.5 x tip-to-foil
  (gen 1: 2.0, relaxed so the clear-line rule can be met); the far foil may lie on either side of the target;
- the tip search is finer (5 deg steps, 5 distances).
Result on 300 base scenes: 5 beside conditions render for 300/300; S beside_far for 231/300 (the rest are logged
as skipped). The 15 non-beside conditions already met the clear-line rule, so their gen-1 data are kept.
The 6 beside conditions are re-run (`MODE=beside`, rows_gen2beside_*.jsonl); the analysis uses the newest
generator version per condition. Gen-1 beside results are reported only as a superseded check.

## Amendment 2 (2026-12-09, before any gen-2 or gen-3 model data were seen)
On visual review the gen-2 beside tips still nearly touched the foil (25 px), which can read as pointing at it,
and in the small circle the foil was sometimes only marginally nearer than another object (76 vs 78 px).
Generator gen 3 for the beside poses: tip 50 px from the foil's edge (+0/10/20/30 if needed); the tip -> target
line must clear every other object by 30 px; every other object must be >= 1.25 x farther from the tip than the
foil. Feasibility on 300 base scenes: M and L beside conditions 300/300; S beside_nb 123/300 and S beside_far
120/300 (the small circle is too crowded; skipped scenes are logged, not replaced). The S beside cells therefore
have smaller n, and paired tests use the base scenes common to both conditions. Gen-3 rows
(rows_gen3beside_*.jsonl) supersede gen 1 and gen 2 for the beside conditions; gen-2 results are kept as a check.
These gen-3 images are the ones used for the human check.
