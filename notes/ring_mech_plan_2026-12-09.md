# Ring study, part 2: why does Qwen3-VL-8B ignore the arrow's direction? (plan, 2026-12-09)

Behavioural result (notes/ring_results_2026-12-09.md): choices follow proximity to the arrow tip; once proximity is
controlled the arrow's direction has ~0 weight. Script: `experiments/r14_ring_mech.py`; jobs: `jobs/submit_ring_mech.sh`.
All scenes: 8 objects, medium ring (r 280), medium arrow (170 px), all-objects lettered question.

| Stage | Question | Method | Size |
|---|---|---|---|
| pairs | Does the answer move at all when only the direction changes? | Direction-only pairs: same tip spot, arrow rotated 30-165 deg to aim at another object (beside: tip next to a foil, gen-3 rules; centre: arrow at the ring centre). Same option order in A and B. | 300 bases (beside ~170 pairs, centre 300), 2 orders |
| probe | Is the direction encoded, and where is it lost? | Ridge probes (5-fold CV R2), every layer, on random arrows (tip and angle independent): angle from shaft tokens / tip-disc tokens / last position; control = cubic in tip position. Last position: object the arrow's line reaches ("aimed") vs nearest object, and aimed with nearest regressed out. | 800 images |
| patch | Which tokens/layers carry the direction into the answer? | A -> B activation patching (shaft, tip disc, all image, text) at 11 layers; restored fraction of logp(t) - logp(t2). | 100 bases |
| knockout | Does the answer depend on reading the tip area? | Block text -> (tip disc / shaft / random disc) attention at layers 12-23 on beside_nb, beside_far, centre, online_d20. | 150 bases |
| attn | Which heads read what? | Attention from the answer position to tip, shaft, target, nearest object, other objects; per layer and head; compare with the hand-scene heads (18:15 etc.). | 150 bases |

Expected if "direction is computed but not read out": probe angle R2 high at the shaft in mid layers, but the last
position decodes the nearest object far better than the aimed one; pairs: small answer change; patching the shaft
restores little, the tip disc little (same in A and B), text at late layers everything; knockout of the tip disc
raises beside accuracy; answer-position attention concentrates on the tip disc and the nearest object.
Alternative "direction never encoded": probe angle R2 low even at the shaft.
