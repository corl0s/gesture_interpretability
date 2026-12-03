# Real-photo evidence for the pointing mechanism (2026-12-02)

Model: Qwen3-VL-8B. Data: YouRefIt test split, 283 frames with exactly one verified pointing hand (MediaPipe index
fingertip; index extended, hand above hip height, MCP->TIP ray through the target box within 20 deg). Partner = another
annotated object of the same scene (one mounted camera per scene video, YouRefIt Sec. 3.1). Question: "Which object is
the person pointing at? A) .. B) ..", both option orders. Method as Kang et al. used for spatial IDs: apply components
found on synthetic minimal pairs to untouched real photos and compare with matched random controls.

## Claims and evidence

| # | Claim | Evidence (real photos) | Control | Status |
|---|---|---|---|---|
| 1 | Proximity bias | acc .34 (other object nearer the fingertip, n 73) vs .81 (target nearer, n 210) | observational split; box-centre noise ~15-30% (r10 sheet) | strong; holds with edge distance and excluding large boxes: .32-.36 [CI to .46] vs .81-.82 (r11) |
| 2 | The bias needs the gesture | person masked: other-nearer acc .34 -> .60 | - | supports |
| 3 | Text reads the fingertip region | head 18:15 attention .108 (tip) vs .010 (random disc), tip > random in 100% of frames | size-matched random disc | strong |
| 4 | That read is used, and only for pointing | knockout text->tip disc (L12-23): 11.2% of correct answers flip vs 0.5% (random disc); language prompt: 0.4% | random disc; language prompt | strong |
| 5 | What is read at the fingertip causes the answer | steering the tip tokens at L20 by (target - other) mean residual: fixes 14.9% of wrong answers, other-nearer .34 -> .43 | same-norm random direction (2.3%), same vector at a random disc (1.1%); McNemar p .003 | causal, dose-dependent: alpha .25-1 at L20 helps (alpha .5: 14 vs 0 fixed, no flips); alpha >= 1.5 and multi-layer = null or harmful; replicates on held-out train (alpha .5: 30 vs 0, p 2e-9; acc .71 -> .76) |
| 6 | The direction is present but not used | HAND direction R2 .78 at L20 (fingertip position alone .01) | position-only decoding | strong |
| 7 | Fingertip tokens converge on the nearest object | tip ~ nearer .75 -> .89 (L20-24); .98 in other-nearer & wrong frames | mirrored disc at the same distance: .63-.73 (flat) | WEAK: mostly locality; fingertip-specific excess +.13 (L0) -> +.22 (L12-22) |
| 8 | The synthetic fix transfers | rank-1 ReFT (synthetic scenes; photo hands cut from 8 YouRefIt test people): other-nearer .34 -> .66, target-nearer .81 -> .82, overall .69 -> .78, language unchanged | same frames, no repeats; r11: .62-.66, CI above base in all splits. CAVEAT: F2 photo hands were cut from 8 YouRefIt TEST people; excluding them: .37 -> .63 (n 60, p .0009); TRAIN split is clean (pending base) | strong, with leakage caveat on test |
| 9 | How the fix works | keeps the direction decodable at the fingertip in late layers (TIP dir R2 at L26 .47 vs .20); does NOT reduce tip ~ nearer | layers 0-12 identical with/without the edit (hook check) | supports |
| 10 | Pointing-specific heads | top-10 synthetic heads: gesture LD -37%, language LD -35%; the 3 tip-reading heads alone hurt language MORE (-4.3 vs -1.1) | matched random heads ~0 | PARTLY: top-10 are general, and no single head is selective (J8), but a held-out GROUP of 8 L19-24 heads is pointing-selective (gesture drop .46 vs language .14; matched .08 / .20; p 8e-17; J14) |

## Story that the evidence supports
The model reads the image around the fingertip in layers 12-23, for pointing questions only. The pointing direction is
present in the hand tokens mid-network but fades before the readout, and what is carried to the answer is dominated by
what lies at the fingertip, so the nearest object wins. The carrying is done by heads that are mostly shared with
ordinary answers, with a pointing-selective group in L19-24. A small nudge of the fingertip content toward the target
changes the answer (replicated on held-out photos), and a rank-1 edit trained on synthetic scenes corrects about half of
the real-photo proximity errors (clean train split: .50 -> .73) by keeping the direction signal alive into the readout.

## Replication (final, 2026-12-03)
- TRAIN split (590 frames; no frame or person overlap with the ReFT hand crops) replicates every test finding:
  knockout flips 11% vs 1.4%; tip attention 10x; heads general; bias .79 vs .50; F2 other-nearer .50 -> .73 [.66,.80];
  steering alpha .5: 30 vs 0 (p 2e-9).
- Qwen2.5-VL-7B (older Qwen generation): fingertip knockout 10% vs 0.5%; bias .73 vs .47; probe pattern the same.

## Caveats to state
- Proximity split uses a box from another frame (static mounted camera per video) and box centres. r10 shows ~3/20
  misplaced boxes and ~3/20 large-box artefacts; r11 (edge distance, large boxes excluded) gives the same conclusions.
- F2's photo hands are crops of 8 YouRefIt TEST-split people: on test report it excluding them (.37 -> .63); the train split
  is fully clean.
- Only the Qwen family so far (Qwen3-VL-8B, Qwen2.5-VL-7B); a non-Qwen family is the main remaining gap.
- Real-photo minimal pairs were tried (pasted objects) and dropped: few frames qualify and the edits look artificial.
- The "tip tokens become the nearest object" probe is mostly locality on real photos (fingertip-specific excess +.13-.23).
