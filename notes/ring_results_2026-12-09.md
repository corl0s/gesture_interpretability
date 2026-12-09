# Ring study: final results (Qwen3-VL-8B, 2026-12-09)

300 base scenes, 48,360 prompts. The beside conditions use generator gen 3 (clear tip-to-target line, tip 50 px from
the foil, foil clearly nearest the tip); the other 15 conditions are generator-independent. Median probability mass on
the option letters: .9995 / .9993 / .9968 (2way / 3way / nway). Full output:
`/projectnb/bu-mlb/vishnuav/deixis/results_ring/qwen3vl-8b/ring/ring_analysis.md` (+ .json). Plan and amendments:
`notes/ring_study_prereg_2026-12-09.md`.

## Accuracy (2way [95% bootstrap CI by base scene]; nway in brackets; chance .50 / .125)
| Exp | Condition | 2way | nway |
|---|---|---|---|
| E1 | centre | .713 [.665, .762] | .574 |
| E1 | on the line, gap .2R | .943 [.917, .967] | .887 |
| E1 | tip beside neighbour (M) | .133 [.098, .170] | .090 |
| E1 | tip beside far object (M) | .005 [.000, .013] | .000 |
| E2 | gap 0 / .2R / .4R / .6R | .997 / .943 / .708 / .640 | .984 / .887 / .561 / .444 |
| E3 | radius S / M / L (centre) | .840 / .713 / .712 | .738 / .574 / .553 |
| E4 | N 8 / 10 / 12 (centre) | .713 / .702 / .628 | .574 / .516 / .334 |
| E5 | arrow short / med / long | .663 / .713 / .863 | .499 / .574 / .776 |
| E6 | beside_nb S / M / L | .142 / .133 / .112 | .124 / .090 / .084 |
| E6 | beside_far S / M / L | .010 / .005 / .002 | .000 / .000 / .000 |
| E0 | no arrow / gap arrow | .490 / .505 | .128 / .448 |
In beside conditions the model picks the object nearest the tip 86–100% of the time (2way). S beside cells have
smaller n (304 / 386 prompts in 2way) because the small circle often cannot satisfy the gen-3 rules.

## Pre-registered tests (Holm-adjusted)
- H1 supported: beside vs centre, McNemar p < .001 in all formats (beside_far 2way: 201 bases right only at centre vs 1).
- H2 supported: OR per .2R step .33 [.29, .37] (2way); .30 (nway).
- H3 supported: OR per radius step .70 [.64, .78] (2way).
- H4 supported: 2way OR .82, Holm p .042; 3way/nway p < .001 (nway .574 → .334).
- H5 (exploratory): longer arrows help, OR 1.72 per step (2way).
- H6 mostly not supported: beside × radius interaction n.s. for beside_nb in every format and for beside_far in 2way;
  significant for beside_far in 3way/nway only. The beside effect is about equally strong at every radius.
- H7 supported: 3way errors in beside_nb go to the tip-side neighbour 792/795 (99.6%); with the arrow at the
  centre they split 53/47 (p .22).

## Choice model (nway, conditional logit, SEs clustered by base scene)
Pooled over all arrow conditions (n 16,335): tip distance −2.52 per 100 px (p ≈ 0); angle from the arrow +0.02 per
45° (p .58); list position −0.05 (p < .001). In every beside condition (where direction and proximity disagree) the
tip-distance weight is strongly negative (−1.7 to −2.6) and the angle weight is zero or positive (+0.14 to +2.4), i.e.
the wrong sign for following the arrow. Read: choices are explained by proximity to the tip; once proximity is
controlled, the arrow's direction carries no weight.

## Caveats
- One model only; synthetic arrow; lettered options.
- Human baseline not yet run: needed to show the gen-3 beside images are solvable by people.
- The "skipped images" count in this ring_analysis.md (S beside_far 165) includes 17 gen-2 skips; the gen-3 count is
  148. Fixed in commit ff59185 (affects only that count).
- Gen-1 and gen-2 beside results (bases 0–99) are kept as a check: beside_nb rose from ~.03 (gen 1) to ~.12 once the
  tip-to-target line was clear; beside_far stayed at 0.
