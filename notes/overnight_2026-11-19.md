# Overnight results, 2026-11-19 (scaled sweep on BU SCC)

Source: reports from the SCC session (batchjob-gesture_interp). Raw files are on SCC under
`/projectnb/bu-mlb/vishnuav/deixis/results_scaled/<model>/` (8B 500-pair run: `results_full/`).
Stimuli: 10 shapes, 4x4 grid, cartoon hand or arrow. E1 is at Kang scale (90 pairs x 16 cells x 4 sizes).
Evidence type: E0 behavioural; E2 correlational; E3/E4 causal.

## E0: behaviour (2000 minimal pairs per cue)
| model | hand acc / both / follows | arrow acc / both / follows |
|---|---|---|
| 2B | .575 / .164 / .822 | .588 / .181 / .831 |
| 4B | .478 / .057 / .478 | .477 / .046 / .468 |
| 8B | .611 / .262 / .830 | .567 / .167 / .717 |
| 32B | .683 / .377 / .945 | .666 / .334 / .968 |

32B follows the cue on 95–97% of pairs but is right only 67–68% of the time. The gap between seeing the cue and acting on it persists even in the strongest model.
4B VERDICT (chk4b, CPU fp32): our loader matches HF exactly (714/714 params identical, same generations). So 4B is genuinely cue-blind in short answers, YET when asked to describe the image it correctly says the hand "points diagonally upward and to the left toward a blue circle". It perceives the direction but doesn't use it to answer. This is the sharpest case of perceive-but-don't-use.
4B ignores the cue: its answers track the no-cue prior. The generations are sane shape names (sometimes "plus" for the cross, which isn't scored yet). A loader-vs-HF check (chk4b) is pending.
8B hand > arrow on both-correct: .262 vs .167, z ~ 7.

## E2: does pointing use the object location map? (8B, Kang scale)
- Object grid R^2 is .957 at L1 and .989 at L27.
- At the referent words, the hand matches the object map (nearest-ID above the 200-permutation null) at "at" in 29/36 layers and at "last" in 27/36. The empty-grid controls stay at 0–6 layers, so these slots encode the referent object, not just a direction.
- The cue words ("hand"/"arrow", "pointing") are above null even on an empty grid, so they encode the pointing direction.
- At the referent words the hand beats the arrow (27–29 layers vs 8–9).

2B (Kang scale) differs:
- The object grid is very clean (R^2 .992 at L12), and hand/"at" is above null on 17/28 layers (peak .5 at L12).
- But the empty-grid controls are NOT near null. arrow_empty/"at" is above null on 20 layers (R^2) and 11 (NN); hand_empty/"at" on 17 (R^2).
- So in 2B the referent word carries location even without objects, i.e. a direction or position code rather than an object-bound referent.
- This suggests scale-dependent processing: 2B's referent slot carries a direction/position code, while 8B's binds to the object. This is a hypothesis to test with 32B. (The E3 cue-patch "support" for it was a belief_shift artifact and has been withdrawn.)

32B E2 (Kang scale; 64 layers): object grid best R^2 .988 at L56.
Hand/"at" nearest-ID is above null on 58/64 layers (peak .688 = 11/16 cells at L9). hand_empty/"at" is at 11/64, hand_empty/"last" at 19/64.
Scale trend for hand/"at" (NN layers above null, with objects vs empty):
| model | with objects | empty grid |
|---|---|---|
| 2B | 61% | 21% |
| 8B | 81% | 17% |
| 32B | 91% | 17% |
- Referent binding at "at" grows with scale. NOTE: the earlier "2B = direction code" reading rested on arrow_empty and R^2; on hand NN, 2B also separates, just more weakly.
- Arrow: a strong direction code in 32B (empty-grid R^2 above null on 59–60/64 layers), with moderate referent NN (29/64).

## E3: activation swapping, image -> text hand-off (correct-both pairs)
| model | pairs (hand / arrow) | image/text crossover (ld_shift) | last picks up | relative depth of crossover |
|---|---|---|---|---|
| 2B (28 L) | 171 / 193 | L14 | L17–19 | ~0.52 |
| 8B (36 L) | 276 / 170 | L19–20 | L23–24 | ~0.54 |
- The same three stages, image -> question text -> answer, at the same relative depth in 2B and 8B, for both cues.
- Cue-patch and object-patch shares (ld_shift, early-layer plateau; these supersede the belief_shift numbers):
  | run | cue patches | object patches |
  |---|---|---|
  | 8B hand (276) | .39–.40 | .22–.23 |
  | 8B arrow (170) | .30–.31 | .19 |
  | 2B hand (171) | .31 | .17–.21 |
  | 2B arrow (193) | .32 | .08–.10 |
  Both fade to ~0 at the hand-off, in step with image_all. In 8B the hand's patches carry more than the arrow's (~.10, about 3 SE); in 2B they carry the same.
- RETRACTED: "2B reads the cue more locally (arrow .83–.92)". That was a belief_shift artifact. In ld_shift, 2B and 8B cue-patch shares are similar (.30–.40).
- RETRACTED: "the arrow's patches carry ~0 at 8B". That was belief_shift; in ld it's .17 (38 pairs) and .30 (170 pairs).
- belief_shift only tracks logP(A), so partial patches that move B can read as ~0, negative or >1. Use ld_shift.

### E3 follows mode: right vs half-wrong pairs (2B hand, 475 pairs; 108 both-right, 367 one-wrong)
"Neither" is empty by construction: the filter LD_x − LD_y > 0.5 excludes both-wrong pairs.
- **Same relay layers.** Both groups hand off image -> text at L14->15, and "last" rises over L16–19. Wrong answers are NOT caused by a missing or late relay. This also rules out the "arrives too late" idea.
- **The cue effect is smaller in absolute terms** in half-wrong pairs: median LD_x−LD_y is 3.1–3.5 nats vs 5.45.
- **The cue's own patches carry less** early on (L2–11: .16–.27 vs .33–.38), and the object patches a bit more (.20–.22 vs .16–.20).
- Revised reading: failures start with a weaker cue signal at the source (early cue-patch encoding), plus more pull from the scene/objects. That signal then passes through an intact relay. So the "relay is the bottleneck" claim needs refining: the relay route is the same, but what enters it is weaker. To check in 8B (whose follows runs are queued).

2B arrow follows (462 pairs; 114 both-right, 348 one-wrong):
- Same relay layers (L14->15) for right and half-wrong pairs, which replicates the hand.
- The absolute cue effect is again smaller in half-wrong pairs (median 3.75–4.1 vs 6.25 nats).
- BUT the cue-patch share is NOT lower in half-wrong arrow pairs (.30–.34 in both groups). So the "weaker cue encoding at the source" pattern is hand-only so far.
- Right pairs start sharing into text earlier (from L7), while half-wrong pairs switch abruptly at L15.
- Robust across cues: the relay timing is the same whether the answer is right or wrong; the absolute cue effect is smaller when wrong.
- Not robust: where the weakness comes from.

8B follows mode (hand 492 pairs: 159 both / 333 half-wrong; arrow 383: 93 / 290):
- The relay layers are the same in all four groups (image -> text crossing at L19–21, last rising at L23–24). This replicates 2B.
- The absolute cue effect is much smaller in half-wrong pairs: median LD gap hand 11.9 vs 6.2–6.5, arrow 12.6 vs 4.2–4.9 nats.
- The cue-patch share is NOT consistent across runs. In half-wrong pairs it is: 2B hand LOWER, 2B arrow SAME, 8B hand HIGHER (.52 vs .42), 8B arrow LOWER (.20–.28 vs .30–.33).
- 8B arrow half-wrong pairs: the hand-off is later and incomplete (text_all slightly negative at L14–17; .27–.43 vs .47–.66 at L19–21; a residual image share stays late). This is the only condition with a relay-timing deficit.
SUMMARY ACROSS 4 RUNS: robust = same relay route plus a smaller cue effect when wrong. Not robust = where the weakness originates. The 8B arrow shows a partial relay delay.

METRIC CORRECTION: the E3 img_cue / img_obj numbers quoted above for correct mode (8B hand .22–.26, arrow .15–.18; 2B arrow .83–.92) are belief_shift. In 2B follows mode with ld_shift, arrow img_cue is .18–.34. The two metrics diverge for small subsets, so the cue-patch comparisons must be redone in ld_shift (requested from SCC). The hand-off layers agree in both metrics.

## E4: steering with object location IDs at the answer position (8B)
Max ID−random flip gap (rows are cues, columns are steering strengths):
| | α=2 | α=5 |
|---|---|---|
| hand (254 / 255 samples) | .776 @ L17 | .526 @ L16 |
| arrow (230 / 226 samples) | .787 @ L17 | .637 @ L16 |
At α=2 both cues have a window of L15–23 (ID flips >= .66–.69, peak ~.91) while random stays <= .18 through L33. This overlaps the E3 hand-off. Larger α is generic damage and moves the window earlier. Steering at "at" or at the cue patches is weak (<= .27).

8B SEED 1 (new layouts) reproduces E4 to within ~0.03: hand α2 .784 @ L17 (seed 0 .776), arrow α2 .805 @ L17 (.787), hand α5 .557 @ L16 (.526). The windows are layout-independent.

2B E4 (232–236 samples): max ID−random gap at "last" (rows are cues, columns are α):
| | α=2 | α=5 |
|---|---|---|
| hand | .595 @ L12 | .349 @ L11 |
| arrow | .550 @ L15 | .275 @ L11 |
- At α=2 the window is L11–18 (ID flips >= .59), i.e. ~0.39–0.64 of depth. 8B is L15–23 (~0.42–0.64), so the same relative position, overlapping 2B's E3 hand-off (L14–15) and its best object-grid layer (L12).
- 2B is more fragile: random flips are .15–.30 even at α=2, so the gaps are smaller than 8B's.
- In 2B, steering at "at" works earlier (L5–8: .29–.32 vs random ~.09) than in 8B (L16–19: .21–.26).

## 32B E3 arrow (342 pairs) — CORRECTS the "same relative depth" claim
image->text crossing at ~L47.5 of 64 = 0.74 of depth (2B 0.52, 8B 0.54); last rises L50–52 (~0.8).
So the relay position is NOT a constant fraction of depth: 32B keeps the cue in image tokens much longer.
Cue-patch share (ld) .40 flat over L2–33 (8B arrow .30), object patches ~.10 (8B .19). 32B hand E3 (375 pairs): crossing L46–47 (~0.73 depth), same as arrow; hand patches alone carry .70 (L2–35) vs arrow .40 (8B hand .40); object patches .21–.24. At 32B the hand's information is strongly localised in the hand patches and differs from the arrow.
8B R0 (YouRefIt, 1251 frames): lang .778 | gesture .265 | both .771 | gesture_mask .075 | lang_mask .747. Adding the gesture never helps (2B: .612 vs .640). Gesture-prompt predictions land closer to the person than the targets are (proximity bias; recompute with the fixed arm).

## YouRefIt (real photos)
8B R1 (1000 same-scene pairs, 2-choice): acc .726, both .49, follows .824; person-masked: acc .595, follows .692
 -> non-gesture cues (where the person stands, mask leaks, mask position) explain part; gesture-specific share = .69 -> .82.
2B R0 (1251 frames, centre-point grounding): lang .640 | gesture-only .222 | both .612 | gesture_mask .070 | lang_mask .621
 -> the gesture carries real but weak information (3x the masked floor); adding it to the sentence slightly HURTS.

## Status / pending
- Pending: 4B triage (chk4b), the 4B suite (held), the 2B E2/E4/follows runs, all of 32B, 8B seed 1, and the follows-mode E3 (right vs wrong relay strength).
- Incidents: follows-mode E3 had a ZeroDivisionError on exact bf16 ties, fixed in ab5b174 (NaN + checkpointing). Two 8B follows runs were lost and resubmitted. SGE job names can't start with a digit (fixed in 80f4170).

## K1: exact Kang spatial-ID replication (Fig 5), 2026-11-25 (SCC, patch applied uncommitted)
90 pairs x 960 images, black canvas, query "Is {b} to the left or right of {a}?", read at b's last sub-token.
Grid R^2 (affine fit of 2-D axis projection to true cells) [95% bootstrap CI over pairs], shuffled-cell null95:
- qwen25vl-7b: best L9 @224 R2 .990 [.988,.991] null95 .61, var_expl .83; L12 best at sizes 74/124 (.985/.986).
- qwen3vl-8b: best L14 at all sizes, R2 .994-.995 [~.993,.995], null95 .46-.61, var_expl .81-.89.
- R2 is ~.97 already at L1 and stays >= .89 to the last layer: the grid is readable at almost every depth,
  so geometry alone does not pick a "binding layer" -> causal tests (Fig 2 steering, Fig 4 mirror swap) are needed.
- behaviour acc field INVALID for qwen25vl-7b (first-token scoring; it answers "The ... is to the right ...");
  qwen3vl-8b .963 unverified. Separate forced-prefix behaviour pass to be written.
- Env: transformers 4.57.6, torch 2.8.0+cu128, fast image processor (default).

## B1 gesture pilot (qwen3vl-8b, 40 scenes, 2312 images, behaviour only), 2026-11-25
Kang-style scenes, 5 objects, real YouRefIt hand cut-outs (9 hands), LEN 340, 10 origins, forced prefix.
acc            photo  cartoon arrow  empty
all            .543   .554    .689   .460
tip-nearest!=T .473   .470    .601   .468  (n=404/cue)
tip-nearest=T  .707   .747    .891   .443  (n=174)
- Hands (real = cartoon) are at chance when the fingertip-nearest object is not the target and below chance
  at large fingertip gaps (.29-.37 beyond 500 px): the model reads a hand as "what is near the fingertip".
  The arrow keeps some direction signal (.60). Realism of the hand is not the bottleneck at 8B.
- Hands add answer-order bias (first-named picked .64 photo / .62 cartoon vs .48 arrow).
- No hand is an outlier (.46-.62). Hand #7 excluded for the full run anyway (thin finger at LEN 340).
- Analysis now also tests pointed cell vs fingertip-nearest cell in the activations (planted-data check OK);
  grid R2 alone cannot separate the two (0.95 for a planted nearest-object code).

## B1 full run (qwen3vl-8b, 300 scenes, 17,260 images, acts at cue/tgt/ans), 2026-11-25
SCC: results_gesture/qwen3vl-8b/gesture_ids/{gesture_stats.json, gesture_ids.pt}; tables in logs/b1_report_qwen3vl8b.txt.
Behaviour (n=4315/cue; 3036 with tip-nearest != target):
              acc   order-bal  pick-first  acc tip-nearest!=T
  photo      .523   .521       .633        .441
  cartoon    .521   .519       .618        .430
  arrow      .647   .648       .469        .546
Activations (decode chance .301; held-out var = within-group variance explained, 2-fold over scenes):
- tgt (target name token): photo = cartoon = arrow to 3 decimals; empty (no objects) at chance; cross-origin >=
  within (L20: .84/.86); spatial-ID nearest .875. -> this is the target object's own spatial ID, not gesture info.
  Expected confound; the tgt position cannot answer Q1 as designed.
- cue ("hand"/"arrow" token), drawn cues: cartoon var cell .15-.20 / angle .30-.39 / cell x origin .55-.67;
  arrow .19-.26 / .44-.58 / .62-.75; decode within .60-.74 vs cross-origin .36-.51.
  -> encodes the drawn direction (orientation from that origin), not the pointed cell.
- cue, real hand (photo, empty): held-out var <= 0 at every layer; decode within .44-.50, cross-origin .34-.41.
  -> a weak signal (cosine decoding above chance) but no linear direction code at the cue token.
- ans: modest cell information at L20-25 for all three cues (arrow var ~.07-.08, decode .77/.71).
- Cartoon encodes direction at the cue token as well as arrow does (cross-origin aside) yet behaves like the photo
  hand (.52), so encoding the direction is not sufficient: the step from direction to object fails.
Caveats: null95 computed only at L1,5,...,33 and is high (.66-.87): grid R2 is not informative here.
spatial_nearest_acc at cue (photo .50 @L27, arrow .56) has no null yet; direction codes correlate with position.

## B2 + mirror swap + B1 nulls (qwen3vl-8b, d3ec43c), 2026-11-26
SCC logs: swap_summary_qwen3vl8b.txt, b2_analyse_qwen3vl8b.txt, b1_report_qwen3vl8b_run2.txt.
Mirror swap (x points at A, y at B, same text; 150 pairs/cue that follow the cue; median ld_shift):
  photo/cartoon/arrow alike: image_all 1.0 to L12, .9 L16, .3 L20, 0 L24; text_all 0 to L12, .1 L16, .7 L20,
  1.0 L24+; img_cue (hand/arrow pixels) .29-.32 L8 -> 0 by L20; cue word 0 and object image tokens 0 at
  EVERY layer; noise and other-hand controls ~0. Followers: photo 150/231, cartoon 150/241, arrow 150/190
  candidates (anti-followers not logged).
  -> pointing moves image -> text at L16-24; the cue-word direction code (B1) is not on the causal path.
B2 tags (held-out by scene parity):
  object image tokens: acc .50-.56 vs chance .30, but empty (no objects) .44 and pointed > fingertip-nearest
  only .51 -> a proximity/hand-nearby effect from the vision encoder, not a pointed tag; swap 0.
  NAME tokens (same object as target vs foil): photo .69 @L26, cartoon .69 @L24, arrow .85 @L22, chance .5,
  empty .49-.52. Emerges L16-26 = the swap's image->text window. behav_r .21 (hands) / .47 (arrow).
  -> candidate gesture binding on the object NAME. For hands it is more accurate than the answers (.69 vs .52).
  Real-hand pixels carry little direction (img_cue var_angle .05-.18 vs cartoon .37-.58, arrow .56-.63).
B1 nulls at every layer: spatial link at cue word well above null (cos .12-.33 vs null95 .01-.09), also for
  empty (no objects) -> the hand word holds a location in spatial-ID code (hand/fingertip place?).
Bug: cross-origin decoding splits by origin side but not by scene, so name-token identity leaks the cell at
  tgt/ans (empty tgt cross .51-.56 vs within .33). Fix: split scenes too.

## Round 2: text swap, name-tag steering, fingertip cell (qwen3vl-8b, dcab47f), 2026-11-26
SCC logs: text_swap_summary_qwen3vl8b.txt, b2_analyse_qwen3vl8b_run2.txt, b1_report_qwen3vl8b_run3.txt.
Candidates (all pairs A/B in one scene+origin): LD_x - LD_y > .5 / < -.5 / median:
  photo .615 / .164 / 1.25 nats; cartoon .680 / .151 / 1.75; arrow .773 / .119 / 4.94.
  -> the real hand DOES move the answer the right way in most pairs, but weakly (1.25 vs 4.94 nats for arrow);
  item biases (first-named, fingertip proximity) then decide the sign, so accuracy stays ~.52.
Text swap, median ld_shift (L20 / L22 / L24 / L28):
  names     photo .13/.11/.06/0   cartoon .09/.08/0/0     arrow .11/.13/.08/.03
  prefix    photo .27/.61/.89/.97 cartoon .28/.67/.89/.97 arrow .26/.64/.88/.95
  last      ~.04/.13/.43/.77 for all cues; text_all .64-.72 / .96-.99 / ~1 / 1
  noise_names and hand_names 0.
  -> the pointing reaches the answer mainly through the answer-prefix tokens ("The hand is pointing at the",
  L20-24), then the last token (L24-28). The names carry ~10%.
Name-tag steering (+s*w at B's name, -s*w at A's, scenes 100-300, w fitted on 0-99), ld_shift L20 / L22:
  s1  photo .13/.13  cartoon .10/.09  arrow .15/.22
  s3  photo .41/.46  cartoon .29/.33  arrow .45/.63;  equal-norm noise 0 everywhere
  -> causal and dose-dependent; s1 ~ the names swap (consistent). A validated but minor route.
Name tag by fingertip (n tgt-nearest 206 / foil-nearest 22 / neither 308), at best layer:
  photo .71/.59/.68, cartoon .69/.64/.69, arrow .93/.77/.80 -> follows pointing, small proximity boost
  (foil-nearest n=22 is small).
Cross-origin with scene split: empty tgt leak gone (.30-.33). Cue token: var_tip_cell > var_target for
  drawn cues (e.g. arrow L25 .27 vs .18), both ~0 for photo -> the cue word holds hand geometry (and is not
  causal: swap 0).

## Replication: qwen25vl-7b B2 tags (Kang's reference model), 2026-11-26
Name tag (chance .5; empty .47-.52): photo .647 @L18, cartoon .679 @L18, arrow .838 @L20 (8B: .69/.69/.85).
  Fingertip split (tgt-nearest / foil-nearest n=22 / neither): photo .66/.73/.64, cartoon .72/.77/.64,
  arrow .89/.86/.80 -> follows pointing, not proximity, as in 8B.
Object image tokens: .54-.59 vs .30 but pointed > fingertip-nearest only .52-.56 and empty .37 -> proximity.
tgt = target's own location (cross-origin .76-.77 @L20); cue word = arm angle (arrow vA .42-.49); real-hand
  pixels carry little direction (img_cue vA .09-.13 vs cartoon .40-.47, arrow .46-.58).
-> The B2 picture replicates across models; the tag peaks ~2 layers earlier (L18-20 of 28 vs L22-26 of 36).

## Replication: qwen25vl-7b swaps + steering; scale sweep 2B, 2026-11-27
Mirror swap (photo/cartoon): same as 8B, ~4 layers earlier: image_all 1 to L12, .57-.67 L16, .11 L18;
  text_all .38-.43 L16, .88-.90 L18, 1 L20+; img_cue .43 L8 -> 0 by L18; cue word and object tokens 0;
  controls ~0.
Text swap: prefix .10-.20 L16, .32-.46 L18, .75-.78 L20, .89-.93 L22; last .33 L20, .88-.91 L22;
  names .14-.17 at L18 only.
Name-tag steering, only at the tag peak L18: s1 .09-.20, s3 .22 photo / .22 cartoon / .57 arrow; noise 0.
Followers (LD_x - LD_y > .5 / < -.5 / median): photo .41/.08/.375, cartoon .40/.05/.375, arrow .62/.04/1.125
  -> 7B follows the hand far more weakly than 8B (8B photo median 1.25).
Scale sweep (behaviour, 40 scenes, n=578/cue; acc / acc when tip-nearest != target / pick-first):
  qwen3vl-2b photo .469/.373/.542, cartoon .502/.410/.557, arrow .512/.402/.543 -> chance for every cue
  (8B: .52/.44, .52/.43, .65/.55). 4B, 32B pending.

## Scale sweep complete + 7B arrow swap, 2026-11-27
Behaviour, pilot scenes 0-40 (n=578/cue; acc / acc when tip-nearest != target / pick-first):
            photo            cartoon          arrow
  2B   .469/.373/.542   .502/.410/.557   .512/.402/.543
  4B   .533/.447/.678   .522/.437/.619   .611/.509/.528
  8B   .543/.473/.64    .554/.470/.62    .689/.601/.48   (pilot, older code)
  32B  .578/.489/.657   .522/.412/.640   .697/.593/.542
-> arrow improves with scale (.51 -> .70); both hands stay at .47-.58 with a first-named bias of .62-.68,
   and below chance when the fingertip is nearest another object, even at 32B. Scale does not fix hands.
7B arrow mirror swap: same as the others (image_all 1 -> .17 at L18; text_all .81 L18, ~1 L20+; cue word and
  object tokens ~0; noise ~0). Followers .685 / wrong way .018 / median 1.25.
Submitted on 638bcc7: tag validation 8985354-55, oracle 8B 8985356-58, tokens 8B 8985359-61,
  oracle 7B (L16/18/20) 8985362-64, tokens 7B 8985365-67.

## Name-tag validation (b2_tag_validate, 638bcc7), 2026-11-27
Scene split (95% CI over scenes): 8B photo .690 [.637,.738] L26, cartoon .690 [.635,.742] L24, arrow .851
  [.814,.884] L22, empty .524 [.472,.577]. 7B photo .647 [.591,.704] L18, cartoon .679 [.625,.727] L18,
  arrow .838 [.793,.879] L20, empty .524.
Pre-registered layer (chosen on one half, tested on the other; mean of the two halves):
  8B photo L22 .59/.77 (mean .68), cartoon L22 .55/.79 (.67), arrow L22 .82/.88 (.85); empty ~.50.
  7B photo .56/.73 (.64), cartoon .58/.59 (.59), arrow .75/.92 (.83).
  The halves differ a lot for hands (scene-to-scene variability); the arrow is stable.
Cross-cue transfer (fit on one cue, test on another, disjoint scenes), best layer:
  8B photo->cartoon .69, photo->arrow .78, cartoon->arrow .77, cartoon->photo .67, arrow->photo .66,
  arrow->cartoon .65; anything with empty ~.50. 7B: .65/.75/.77/.65/.64/.63.
  -> one shared "pointed at" code for real hand, cartoon and arrow.
BUG: the held-out-hands split equalled the scene-parity split (scene gets hands[scene % 8]; every-other hand =
  even scenes). Fixed in 2ee982c (first/second half of hands); rerun pending.

## Oracle injection 8B (b3_oracle, jobs 8985356-58), 2026-11-27
Scenes 100-200 (directions fitted on 0-99), n=1328/cue. +s*w at target name, -s*w at foil name (s=1 = the
natural tag size); anti = reversed; noise = equal norm. acc (acc when tip-nearest != target, pick-first):
            base              oracle L22 s1/s3/s5     anti L22 s5       noise L22 s5
  photo    .505 (.421, .628)  .538 / .609 / .668      .355 (.271)       .503
  cartoon  .513 (.425, .597)  .538 / .587 / .629      .399 (.306)       .517
  arrow    .621 (.516, .471)  .669 / .752 / .814      .349 (.229)       .615
  L20 is close to L22 (photo s5 .649, arrow .782); L24 is weaker (photo s5 .569, arrow .733): by L24 the
  information has moved off the names (text swap: prefix .89 at L24), so writing on the names comes too late.
  Order-balanced acc tracks acc; pick-first-named barely moves (photo .62-.63 in every condition).
-> The tag is causal in both directions (oracle up, anti down, monotonic in s; noise flat) and helps the hard
   cases (photo tip-nearest-not-target .42 -> .61). At its natural size (s1) it adds only ~3 points: the
   read-out gain is low. Even 5x the tag leaves the first-named bias untouched, so the bias is a separate
   pathway, not a weak tag.

## Per-token swap map 8B (b2_swap --token_layers, jobs 8985359-61), 2026-11-27
Median ld_shift when one text token is swapped (100 following pairs/cue). Prompt "... Is the <cue> pointing
at#1 the A or the B?" + prefix "The <cue> is#1 pointing at#2 the#4" (the#4 = last token, equals "last").
                 L18   L20   L22   L24   L26
  photo  at#1   .095  .100  .051  0     0
         at#2   0     .078  .255  .368  .196
         last   0     .050  .132  .439  .716
  cartoon at#1  .100  .155  .051  0     0  | at#2 .023 .095 .321 .400 .190 | last 0 .041 .125 .450 .750
  arrow  at#1   .107  .135  .060  0     0  | at#2 .037 .100 .333 .358 .211 | last 0 .050 .131 .439 .713
  Smaller: prefix " is" (.07-.17 at L22), names (<= .18, nameA-2 for photo), " pointing" (<= .07).
-> Route: names (tag, L18-22) -> question " at" (L18-20) -> prefix " at" (L22-24) -> last token (L24+).
   The preposition "at" collects the pointed-at referent, the same for all three cues. No single token
   carries it all at L22 (sum of tokens ~ the prefix swap .61): spread over the prefix, then the last token.

## Oracle + token map 7B (jobs 8985362-67), 2026-11-27
Oracle (scenes 100-200, n=1328/cue; layers 16/18/20). Only L18 works (as with steering):
            base (tipNNT, 1st)   oracle L18 s1/s3/s5     anti L18 s5   noise L18 s5
  photo    .451 (.379, .596)     .469 / .512 / .545      .371          .454
  cartoon  .444 (.363, .576)     .462 / .499 / .538      .358          .441
  arrow    .528 (.402, .510)     .593 / .705 / .751      .281          .529
  L16 and L20: <= +.02 (hands), +.06/.14 (arrow s5). Pick-first-named unchanged (.58-.61 hands).
-> Same as 8B: causal both ways, noise flat, low gain at natural size, first-named bias untouched; the 7B
   window is a single layer (L18) and the hands only get to ~.54 even at 5x.
Token map (median ld_shift, 100 pairs/cue):   L16   L18   L20   L22   L24
  at#1 (question)     photo .111 .082 0 | cartoon .111 .125 0 | arrow .124 .130 .027
  at#2 (prefix)       photo .109 .176 .394 0 | cartoon .069 .154 .333 0 | arrow .042 .110 .315 .027
  last                photo .011 .125 .333 .894 .909 | cartoon 0 .106 .333 .889 .929 | arrow .020 .076 .333 .889 .938
  " is", " pointing": <= .11 (smaller than 8B); names <= .13.
-> Same route as 8B (at#1 -> at#2 -> last), about 2 layers earlier; the last token holds ~.89 by L22.

## Held-out hands, fixed split (tagval2 8993328-29), 2026-11-27
Hands half A = first 4 of the 8 sorted hands (rows split 1604 even / 1568 odd scenes, so not scene parity).
Fit on scenes with half-A hands, test on the other hands, and the reverse (best layer; scene-split for comparison):
            8B held-out hands (scene split)    7B held-out hands (scene split)
  photo     .621 L22 (.690)                    .595 L18 (.647)
  cartoon   .636 L22 (.690)                    .621 L18 (.679)
  arrow     .858 L22 (.851)                    .869 L20 (.838)
  empty     .522 (.524)                        .535 (.524)
-> The tag carries over to hands it was not fitted on (.60-.64, above chance), with a drop of .05-.08 for the
   hand cues. The cartoon does not use the hand photo at all (draw_hand), so for the cartoon this split is
   just another scene grouping (scene % 8 in 0-3 vs 4-7), and it drops as much (.69 -> .64) as the real
   hand (.69 -> .62). So the drop is scene-group variability (prereg halves already range .55-.79), with
   no clear extra cost from an unseen hand appearance. Arrow unchanged.

## Attention 8B (b3_attention 8993330-32, analysis 8993338), 2026-11-27
Scenes 100-160, n=801/cue. Per head, order-balanced acc of "attends more to target than foil"; the head is
picked on even scenes and scored on odd (and the reverse); rho = Spearman of that head's score with LD.
                               arrow: acc (heads)        rho   | cartoon | photo
  at2 -> name (tgt>foil)       .698 (L21h15 both halves) .30   | .522    | .551
  last -> name                 .666 (L23h28 / L26h20)    .82   | .540    | .529
  is -> name                   .614 (L22h31 both)        .23   | .530    | .505
  at1 -> object image          .592 (L21h31 / L23h28)    .71   | .484    | .494
  at2 -> object image          .603 (L21h8 / L25h30)     .75   | .504    | .504
  last -> object image         .638 (L27h28 both)        .80   | .544    | .487
  name -> own object image     .99-1.0 at L14+ for every cue (sanity: names bind their own picture)
  Best single head per layer: arrow rises from ~.52 (L12-18) to .63-.67 (L20-26); hands stay .50-.57.
Mean attention mass: at1 -> image peaks at L18 (.58-.64; the at1 swap effect is L18-20); the cue word looks
  at the cue most at L18 (cartoon .15, photo .11, arrow .08); at2 -> each name ~.05-.065 at L20 (no
  target/foil difference for hands).
-> For the arrow there are specific heads at L21-27 that read the target (its name, and its picture
   directly), stable across halves, and their preference tracks the answer (rho .7-.8). For both hands no
   head separates target from foil (held-out .48-.55), although the tag is decodable on the names (.69)
   and injecting it helps: the read-out heads exist but the hand's tag is too weak for them to pick up.
   Caveat: attention weight is not information flow; next is ablating these heads.

## Attention 7B (8993333-35, analysis 8993339), 2026-11-27
Same analysis, n=801/cue. Held-out selected head acc, arrow / cartoon / photo:
  at2 -> name .489 / .502 / .484;  last -> name .561 / .518 / .526;  at1 -> object .562 / .532 / .525;
  last -> object .518 / .507 / .508;  name -> at1 .605 (L17h27 both halves, rho .60) / .524 / .489;
  name -> img_cue .571 / .604 / .596 (L21h18 both halves; rho .11-.23);  name -> own object .99 (all).
Mass: at1 -> image peaks L14-16 (.43-.50), two layers before 8B; cue word -> cue peaks L14 (cartoon .15).
-> 7B has no strong target-reading head, not even for the arrow. This matches its behaviour: 7B arrow is
   .53 on scenes 100-200 (8B arrow .62, which has heads at .64-.70). The tag is still on the names (arrow
   .84) and injecting it works at L18, so in 7B the tag is written but barely read by attention. The one
   consistent arrow head is the target name attending to question "at" (L17h27): a candidate writer of the tag.
   7B ablation (heads from 7B arrow.pt) is therefore a weak test.

## Overnight 2026-11-28: reach, proximity, aids, amplification (c44c447, shipped to SCC as a patch)
Laptop smoke, qwen3vl-2b, stand-in hand, 2 scenes (n=22-35): PRELIMINARY, sizes too small to quote.
  reach: far .50/.50/.55 (photo/cartoon/arrow) -> near .82/.95/1.0 -> touch 1.0/1.0/1.0.
  foil_side (fingertip next to the foil, pointing at the target): cartoon .00, arrow .25 (far on same pairs .59).
  -> the model picks the object the fingertip is near, not the one it points at.
  prompts (cartoon): base .54 balanced; instruction .50 (no help); drawn dashed ray .91 (avg of orders .94);
  ray with the hand erased .83.
Design notes: near/touch slide the same cue along its ray (size, angle, appearance unchanged; base floats
inside the canvas). foil_side: tip 110 px from the foil centre, cue aimed at the target, ray >= 88 px from
the foil, tip nearest the foil, no cue/box overlap. Amplification: raw name projections on the tag direction
are dominated by word position (2B smoke: readout picks the first-named 100%), so ampc centres by slot and
name with running means (label-free).

CAVEAT (found by SCC): attention 8993330-35 and ablation 8995694-99 ran without --exclude_hands (12 hands,
not 8; the scene -> hand assignment, and so the valid pairs, differ from the other runs). Arrow and cartoon
never draw a hand photo, so the arrow-picked heads and the arrow ablation stand; photo attention/ablation
include the 4 excluded hands. Kept (decision: no rerun unless the arrow ablation is interesting).
## Head ablation 8B photo (8995694; heads picked on arrow; scenes 200-260, n=851, 12 hands)
  base .541 | name_readers .522 (LD drop .26) | obj_lookers .544 | both .529 | random same-layer sets .532-.551
  (LD drop -.04 to .21). -> No effect on the real hand beyond random heads (as expected: no head reads the
  target for photo). Arrow ablation pending.
## Head ablation 8B cartoon (8995695): base .546 | name_readers .528 (LD drop .21) | obj_lookers .541 |
  random .537-.563 (drops -.10 to .18). Same as photo: no effect beyond random. obj_lookers lower
  pick-first-named in both hand cues (photo .64 -> .56, cartoon .62 -> .57): those heads feed part of the
  first-named bias.
## Head ablation 8B arrow (8995696; n=851): NEGATIVE
  base .656 (LD 5.9) | name_readers .642 (LD drop 1.15) | obj_lookers .669 (drop -.38) | both .671 (-.40) |
  random sets .643-.663 (drops .37-1.03).
-> Zeroing the 10-18 heads whose attention picks out the target does not hurt the arrow answer beyond random
   heads (name_readers marginally more LD drop). The attention preference is a correlate, not a bottleneck:
   the target information reaches the answer redundantly (many heads / the residual stream, consistent with
   the name-tag steering and the token map). Not pursued further tonight (larger sets / path patching would
   be the next step if needed).
## Head ablation 7B photo (8995697; heads from 7B arrow.pt, L18-24; n=851, 12 hands)
  acc .498 base, .489-.498 picked sets, .489-.514 random: no change (at chance). Picked sets raise the
  first-named bias (.60 -> .65/.67/.68; random .59-.64): in 7B these heads counteract the order bias rather
  than carry the target.
## Head ablation 7B cartoon (8995698): acc .474 base, .477-.483 picked, .476-.483 random: no change. Picked
  obj_lookers/both again raise first-named bias (.58 -> .63/.64; random .55-.61).
## Head ablation 7B arrow (8995699): base .569 | picked .563-.572 | random .568-.588: no effect (expected:
  7B had no clear reader heads). Ablation summary: no attention-head bottleneck in either model; the picked
  heads modulate the first-named bias, not the target.
## Reach 8B photo (8995748; scenes 100-200, 8 hands): far .576 -> near .846 -> touch .965 (n=742);
  foil_side .100 (n=1090; median LD -6.5) vs far on the same pairs .521.
-> CONFIRMED at 8B with real hands: the model answers with the object nearest the fingertip, not the one
   the hand points at. Built b3_tag_probe (is the name tag itself proximity-driven?); 2B smoke: tag on
   foil_side .21 (L16) / .43 (L20), far .65, touch 1.0 -> the tag follows the fingertip too.
## Reach 8B cartoon (8995749): far .597 -> near .883 -> touch .978 (n=742); foil_side .052 (n=1090, median
  LD -8.25) vs far on the same pairs .526. Same as photo, stronger.
## Reach 8B arrow (8995750): far .712 -> near .996 -> touch .996; foil_side .055 (median LD -16) vs far on
  the same pairs .612.
-> All three cues: the answer is the object nearest the tip. Direction is used only weakly and only for the
   arrow: far, tip nearest another object, arrow .58 vs photo .45 / cartoon .48 (proximity alone predicts
   < .5 there). Summary 8B, acc far / near / touch / foil_side:
     photo .58/.85/.97/.10   cartoon .60/.88/.98/.05   arrow .71/1.00/1.00/.06
## Prompts 8B photo (8995751; n=812, both name orders): POSITIVE
  order-balanced acc: base .505 | instruction .536 | drawn dashed ray from the fingertip .929 (avg of orders
  .935) | ray with the hand erased .876. When the fingertip is nearest another object: base .441, ray .909.
-> The model follows an explicit line; it does not extend the finger. Open question: is that line tracing
   or contact (the line runs through the target)? -> ray-length sweep.
## Prompts 8B cartoon (8995752; n=812): base .513 | instruction .527 | ray .959 | ray only .874; fingertip
  nearest another object: base .447, ray .950. Hand + ray beats ray alone mostly when the target is named
  second (the hand helps against the first-named bias once the line is there).
## Prompts 8B arrow (8995753; n=812): base .632 | instruction .648 | ray .821 | ray only .987; fingertip
  nearest another object: base .533, ray .769, ray only .984.
-> For the arrow, adding the drawn line to the arrow is WORSE than the line alone (.82 vs .99): the arrow's
   tip (and its proximity to another object) competes with the line. For hands it is the reverse.
   ray_only images are identical across cues (cue erased, same tip and line); only the question word differs:
   "arrow" .99 vs "hand" .87-.88 -> with "arrow" in the question the dashed line itself is read as the arrow.
   8B prompts summary (order-balanced): base .50/.51/.63, ray .93/.96/.82, ray only .88/.87/.99 (photo/cartoon/arrow).
## Amplify 8B photo/cartoon (8995755-56; n=812): WEAK / NEGATIVE
  Raw readout/amp = mostly a first-named push (readout pick-first .90-1.0; amp raises pick-first to .7-.85,
  acc <= base). Centred (label-free) readout .536 photo / .555 cartoon at L22 (base .511/.503); best centred
  amplification +.02/+.03 (photo ampc_L22_a10 .528, cartoon ampc_L22_a30 .537). Random directions flat.
-> Read per image and without labels, the tag carries little: ~.54-.56, well below the .69 of the
   validation (which compares the same object as target vs foil within a scene/origin, i.e. uses other
   images). Making it louder does not fix far pointing; the drawn ray (+.42) dwarfs it.
## Amplify 8B photo with the arrow's direction (8995759): readoutc L22 .541, ampc_L22_a10 .530 (own photo
  direction .536/.528): the arrow's tag direction works as well on the hand (shared code), equally weak.
## Amplify 8B arrow (8995758): base .632; best ampc_L22_a3 .648 (+.015); centred readout L22 .646. a30
  overshoots. 8B amplification overall: <= +.02-.05 for every cue. Closed as a fix direction.
## Reach 7B photo (8995760): far .496 -> near .778 -> touch .927; foil_side .204 (far on same pairs .446).
  Same proximity reading as 8B, with smaller margins (touch median LD 3.4 vs 12.7).
## Reach 7B cartoon (8995761): far .503 -> near .818 -> touch .923; foil_side .145 (far on same pairs .439).
## Reach 7B arrow (8995762): far .627 -> near .985 -> touch .997; foil_side .152.
  7B summary far/near/touch/foil_side: photo .50/.78/.93/.20, cartoon .50/.82/.92/.15, arrow .63/.99/1.0/.15.
  Both model families answer with the object nearest the tip, for every cue.
## Prompts 7B photo (8995763; n=812): base .449 | instruction .469 | ray .785 | ray only .847; fingertip
  nearest another object: base .389, ray .730, ray only .853. In 7B the hand pulls against the line (as the
  arrow does in 8B).
## Prompts 7B cartoon (8995764): base .450 | instruction .460 | ray .765 | ray only .847.
## Prompts 7B arrow (8995765): base .534 | instruction .527 | arrow + ray .655 | ray only .954 (the arrow
  competes with the line even more than in 8B).
  7B prompts summary (order-balanced): base .45/.45/.53, ray .79/.76/.66, ray only .85/.85/.95.
## Boost x3 8B arrow (8995766; n=863): name_readers .665, obj_lookers .651, both .662 vs base .655 and random
  .642-.664: no gain. With the ablation: these heads are not a bottleneck in either direction.
## Boost x3 8B photo (8995767; n=863): .529-.540 vs base .539, random .523-.553: nothing; first-named bias
  up (.62 -> .65-.70). Head boost closed.
## Tag probe 8B photo (8996180; tag summed over both name orders): KEY MECHANISM RESULT
  cond (n)          behaviour   tag acc L20 / L22 / L24
  far (812)         .525        .530 / .569 / .552
  near (438)        .879        .840 / .833 / .829
  touch (438)       .977        .982 / .970 / .970
  foil_side (664)   .080        .196 / .154 / .197   (tag mean strongly negative: -80 at L22)
-> The "pointed at" name tag IS a fingertip-proximity tag: it marks the object next to the fingertip, and
   it tracks the answer across all four placements. The model does not compute the ray and then fail to
   read it out; the code itself is "nearest the tip". Slightly more target info in the tag than in the
   answer at far (L22 .57 vs .53), same size as the amplification gain.
   Revised Q1: the gesture becomes a tag on the name of the object nearest the pointer's tip.
## Tag probe 8B cartoon (8996181): behaviour / tag L20-24: far .514 / .55-.56; near .922 / .88-.90;
  touch .986 / .98; foil_side .051 / .11-.14. Same as photo: proximity tag.
## Amplify 7B photo (8995768): base .444; centred tag readout .515 (L16) / .536 (L18); amplification
  (ampc) <= .471. As 8B: the tag holds a little more than the answer shows, re-injecting it barely helps.
## Tag probe 8B arrow (8996182): behaviour / tag L20-24: far .636 / .62-.65; near .998 / .998; touch 1.0 / 1.0;
  foil_side .045 / .08-.13. Tag = answer, one to one. (Tag magnitudes 5-10x the hands', but each cue uses its
  own direction w with its own norm, so magnitudes are not comparable across cues.)
  8B tag probe summary: for every cue the name tag marks the object nearest the tip.
## Ray sweep 8B photo (8996255; n=812; order-balanced acc)
  none .505 | 25% .607 | 50% .674 | 75% .769 | to target edge .910 | full .929 | toward the foil .109
  split by where the line ends: end nearest target .73/.77/.83 (25/50/75%) vs end nearest another object
  .52/.56/.63.
-> Mostly the same proximity rule with the line's end as the new "tip" (a line toward the foil sends the
   answer to the foil: .11). A small direction component: when the line's end is nearer another object,
   accuracy still rises with length (.52 -> .63).
## Ray sweep 8B arrow (8996256): none .632 | 25% .689 | 50% .721 | 75% .763 | edge .821 | full .821 |
  toward the foil .370. End nearest target .84-.91 vs other .54-.59. Same end-proximity rule; the arrow's
  own tip competes with the line (wrong only falls to .37; photo .11).
## Fine-tune 8B (8995830; LoRA r8 on q/k/v/o, 7.67M params; 4000 samples of far photo+cartoon, 4 hands,
  scenes 300+; eval scenes 100-160): POSITIVE
  train acc: chance until ~step 600, .87 by 1000, ~.97 from 1400.
                          before -> after (order-balanced)
  photo far               .511 -> .984   (seen hands .503 -> .988, held-out hands .517 -> .981)
  cartoon far             .507 -> .995
  arrow far (not trained) .635 -> .939
  near                    .83/.86/.99 -> .99/1.0/1.0
  foil_side               photo .084 -> .425 (held-out hands .388), cartoon .052 -> .308, arrow .047 -> .217
-> A small LoRA teaches far pointing: it transfers to unseen hands and to the untrained arrow, and keeps near
   at ~1.0 (so it is not an anti-proximity shortcut). On foil_side (never trained) proximity still mostly
   wins, though less (.08 -> .42): direction learned, the proximity prior not removed.
   Next: tag probe with the LoRA loaded (does the same name tag now mark the pointed object?).
## Tag probe --rays 8B photo (8997010; non-ray rows identical to 8996180, so the patch did not change them)
  cond          behaviour   tag L20 / L22 / L24
  ray_full      .935        .910 / .948 / .931
  ray_half      .697        .620 / .701 / .677
  ray_wrong     .095        .110 / .136 / .144
-> The drawn line moves the name tag exactly as it moves the answer: one mechanism for the failure and the
   fix. The model tags the object at the end of the pointing mark (fingertip or drawn line) and answers
   with the tagged object.
## Tag probe --rays 8B arrow (8997011): behaviour / tag L22: ray_full .818 / .835, ray_half .720 / .702,
  ray_wrong .366 / .400 (tag mean -109 vs -550 on foil_side: arrowhead and wrong line roughly cancel).
  The tag tracks the answer under the drawn line for the arrow too.
## Tag probe on the FINE-TUNED 8B, base tag direction (8997336; photo): FT REPAIRS THE SAME TAG
  cond          behaviour   tag L20 / L22 / L24      (base model: behaviour, tag L22)
  far           .983        .725 / .980 / .968       (.525, .569)
  near          .993        .964 / .975 / .993       (.879, .833)
  touch         .980        .991 / .961 / .980       (.977, .970)
  foil_side     .429        .027 / .449 / .285       (.080, .154)
  ray_full      .974        .837 / .974 / .975       (.935, .948)
  ray_half      .963        .716 / .961 / .936       (.697, .701)
  ray_wrong     .922        .499 / .913 / .856       (.095, .136)
-> After fine-tuning, the base model's own tag direction marks the POINTED object at L22 (.57 -> .98) and
   tracks the answer in every condition. At L20 the tag is still mostly proximity (foil_side .03): the fix
   overrides the proximity tag between L20 and L22. The fine-tuned model now follows the hand over a drawn
   line in the wrong direction (.09 -> .92). Same code, re-targeted: Kang-style "fine-tuning strengthens
   the existing mechanism".

## MORNING SUMMARY 2026-11-28 (8B unless noted; 7B agrees wherever run)
1. Failure explained (Q3). The model answers with the object nearest the pointer's tip, not the pointed one:
   far/near/touch/fingertip-next-to-the-foil = photo .58/.85/.97/.10, cartoon .60/.88/.98/.05, arrow
   .71/1.0/1.0/.06 (7B: same pattern). Only the arrow shows a little direction use.
2. Mechanism (Q1 revised). The "pointed at" name tag is a proximity tag: it tracks the answer in all four
   placements (e.g. photo foil_side tag .15, answer .08) and moves with a drawn line (full .95, half .70,
   wrong-way .14). The gesture becomes "the object at the end of the pointing mark".
3. Fixes.
   - Drawn ray from the fingertip (inference-time): photo .50 -> .93, cartoon .51 -> .96, arrow .63 -> .82
     (ray alone .99 for "arrow"). Works by moving the mark's end, not by teaching direction.
   - LoRA fine-tune (4000 far images, hands+cartoon, half the hands): photo .51 -> .98 (held-out hands .98),
     cartoon .995, arrow (untrained) .63 -> .94; fingertip next to the foil .08 -> .42.
   - The fine-tuned model writes the BASE model's tag onto the pointed object at L22 (.57 -> .98; at L20 it is
     still proximity), and now follows the hand over a wrong-way drawn line (.09 -> .92).
4. Dead ends (recorded): instruction prompt (+.02-.05), label-free tag amplification (+.02-.05), head
   ablation/boost (no effect beyond random heads: no single-head bottleneck).
Open: LoRA layer localisation (queued), 7B tag probe / ray sweep / fine-tune, reach at 2B/4B/32B.
## Tag probe 7B photo (8996183; L16/18/20): behaviour / tag L18-20: far .447 / .55-.57; near .788 / .84-.86;
  touch .932 / .94; foil_side .173 / .27-.28. Same proximity tag as 8B; at far the 7B tag holds ~.10 more
  than its answer uses (cf. centred readout .536 vs .444).
## LoRA localisation 8B photo (8997579; fine-tune lora_r8 enabled per layer set, scenes 100-120, both orders)
  adapter spectral norm: q/o largest at L10-18 (o .6-.74 at L11-14), falls after L19 (o ~.27-.35 from L20).
  set          far acc / median LD    foil_side acc / median LD
  none         .529 / 1.0             .080 / -13.75
  all          .985 / 30.2            .414 / -3.88
  win 0-5      .566                   .038
  win 6-11     .661                   .030
  win 12-17    .923 / 20.4            .169
  win 18-23    .595                   .093
  win 24-29    .533                   .080
  win 30-35    .537                   .072
  upto 17      .985 / 38.4            .232      from 18   .595   .068
  upto 21      .985 / 41.75           .409      from 22   .529   .068
  upto 25      .985 / 41.9            .422      from 26   .526   .072
-> The far fix lives in L0-17, mostly L12-17 (.92 alone); L18+ alone does nothing. The foil_side gain needs
   L18-21 on top (.23 -> .41). With the tag probe (FT tag at L20 still proximity, L22 pointed): the adapters
   change something upstream in L12-17 that becomes the name tag only by L22; L18-21 is where it partly
   overrides the fingertip-proximity tag.
   Next (queued): (a) direction training: train with far+near+foil_side mixed, eval also touch and
   foil_side_wide (170 px, unseen distance): can the model learn to follow the direction when proximity is
   decorrelated, and does it transfer to the untrained arrow? (b) adapters only in L12-17, trained: does a
   6-layer LoRA reproduce the far fix? (c) the r8 adapters at image-token vs text positions only (is the fix in
   how the image is encoded or how the text reads it?). (d) FT tag probe at L12-18 (where the tag flips).
## Tag probe 7B cartoon (8996184; n=812): behaviour / tag acc L16 / L18 / L20 (mean at L20)
  far .443 / .576 / .554 / .553 (2.7); near .822 / .687 / .840 / .865 (33.7); touch .938 / .779 / .950 / .927
  (51.3); foil_side .142 / .369 / .191 / .196 (-33.9). Same proximity tag as 7B photo and 8B. At far the tag is
  ~.11 above behaviour but with a near-zero margin (mean 2.7 vs 34-51 near/touch): a weak residue of direction.
## LoRA by position 8B photo (8998362; lora_r8 adapters applied only at image-token or only at text positions)
  set               far acc / med LD    foil_side acc
  none              .533 / 0.9          .084
  all               .985 / 30.5         .422
  all@image         .861 / 15.0         .101
  all@text          .891 / 17.6         .198
  upto_21@image     .854                .101
  upto_21@text      .894                .177
  win_12-17@image   .726                .084
  win_12-17@text    .697                .046
  (win_12-17 both .920 / .148; upto_21 both .985 / .409)
-> The far fix runs on two partly redundant routes: re-encoding the image tokens (.86) and changing how the
   text positions read them (.89); together .985. In L12-17 the two halves are each ~.70 and need each other.
   The foil_side gain (.08 -> .42) needs both at once (image .10, text .20): overriding the fingertip-proximity
   tag takes a changed image representation AND a changed reader. So the fix is not "just a new readout": part
   of it is in the image tokens (direction information written there), consistent with the drawn-ray result
   (the base model reads the image end-point; the FT model changes what the image tokens say).
## DIRECTION TRAINING 8B (8998361; lora_dir: LoRA r8 all layers, 4000 samples, train placements far+near+foil_side
  mixed, photo+cartoon, 4 train hands): STRONG POSITIVE
  train acc: chance until ~step 1200 (longer than far-only, ~600), .865 at 2200, .935-.965 by 3800-4000.
                          before -> after   (held-out hands)    lora_r8 (far-only training) after
  photo far               .517 -> .905      (.884)              .984
  photo foil_side         .086 -> .925      (.915)              .425
  photo foil_side_wide    .136 -> .928      (.913)   170 px, distance never trained
  photo near / touch      .835/.964 -> .936/.931
  cartoon far / foil_side / wide   .974 / .926 / .951
  arrow (untrained cue)   far .638 -> .900, foil_side .045 -> .601, foil_side_wide .063 -> .814
-> With proximity decorrelated in training, the model learns to follow the pointing DIRECTION: fingertip next
   to the wrong object .09 -> .92, at an unseen distance .93, on held-out hands within .02-.05 of seen hands,
   and partly on the untrained arrow (.60/.81). Cost: far .98 -> .905, touch .96 -> .93 (training still
   improving at 4000). So the base model's failure is not a capacity limit: the direction is recoverable by
   a 7.7M-param attention LoRA.
   Next (queued): tag probe of lora_dir (does the base tag now mark the pointed object on foil_side?), layer /
   position localisation of lora_dir, 8000-sample run (does far recover?), 7B direction training.

# 2026-11-29 batch (queue stalled ~11 h on fair-share, then cleared on its own)

## DIRECTION TRAINING 8B, 8000 samples (8999196, lora_dir8k): far recovers, near-ceiling everywhere
  train acc .54@1k, .90@2k, .97@4k, .99@6-8k.   after (seen / held-out hands)   [lora_dir 4k]
  photo far .985 (.997/.976) [.905]; foil_side .996 [.925]; near .979 [.94]; touch .951 [.93] (touch untrained);
  foil_side_wide .982 [.93]; cartoon far/foil/wide .998/.997/.999; arrow (untrained cue) far .958 [.90],
  foil_side .865 [.60], wide .947 [.81].
-> The 4k cost on the easy case was undertraining. Direction is fully learnable; held-out hand gap <3.5 pts.

## TAG PROBE of lora_dir (8999194 photo, 8999195 arrow): the correct tag is written late, at L22
  photo  beh | tag L16/18/20/22/24:  far .916 | .55 .57 .58 .90 .88;  foil_side .931 | .39 .29 .11 .82 .62
  arrow  far .895 | .53 .61 .73 .89 .87;  foil_side .613 | .31 .20 .15 .62 .57
  rays (photo): full .968, half .947, wrong .688 (tag L22 .68: the FT model now partly resists a wrong ray).
-> Through L20 the base proximity tag is still there (foil_side L20 = .11, pointing at the foil); at L22 it
   flips to the target. Together with llD (below: layers from 22 on contribute nothing, upto_21 is enough) the
   picture is: the adapter computes direction in L12-21 and writes it into the SAME name tag at L22. No new
   readout channel; the existing tag is overwritten. (Q2: still no separate pointing code.)

## LoRA-LAYERS of lora_dir (8999198)       far    foil_side
  none .526 .080 | all .920 .937 | win12-17 .850 .414 | win18-23 .639 .342 | upto_17 .869 .443 |
  upto_21 .909 .903 | from_22 .537 .076 | all@image .730 .110 | all@text .836 .806 | upto_21@text .825 .785
-> Far is mostly L12-17 (as for far-only lora_r8). Overriding the proximity tag (foil_side) needs L18-21 as
   well, and is done almost entirely at TEXT positions (.81 vs .11 at image). Adapter norms: o-proj peaks
   L12-15, q-proj peaks L18-19 (.71/.82) -> mid layers write, L18-19 queries re-read the image.

## FAR-ONLY LoRA ON L12-17 ONLY (8998364, 1.28M params): far .950 (held-out .938), foil_side .366, near .946.
   arrow far .849. Six layers suffice for far; far-only training never fixes the side bias wherever it sits.
## TAG PROBE of far-only lora_r8, early layers (8998363): far beh .984 but tag L12-18 .48-.58 (chance);
   foil_side beh .419, tag -> foil by L18 (.25). Early layers carry no target tag even when behaviour is fixed.

## ACTIVATION TRANSPLANT (9010490, mean lora_dir - base delta, img L12-17 / txt L18-21): FAILS
  acc (tag L22)      far           foil_side      foil_side_wide
  none               .528          .080           .112
  lora (ceiling)     .915 (.90)    .943 (.81)     .939 (.82)
  best img           .600 a1       .128 a2        .173 a2
  best txt           .554 a.5      .595 a2 (.23)  .590 a2
  best both          .626 a1       .554 a2 (.31)  .547 a2
  random (norm-matched) a2   .452  .330           .336
-> A fixed additive vector recovers +10 pts of the +39 far gain; on foil_side half the txt gain is matched by
   a random vector of equal norm (it breaks the side bias, not the direction), and the L22 tag stays at .2-.3.
   The LoRA effect is INPUT-DEPENDENT: it depends on where the hand points in each image. A steering vector
   (ActAdd/ITI style, Fix 2) cannot express it -> the activation-level fix has to be a learned, input-
   conditioned intervention (ReFT-style, Fix 3) at L12-21, text positions essential for foil_side.

## CUE CONFLICT, hand vs drawn dashed line (9010711 base, 9010712 lora_dir), photo
  hand_target_acc             base   lora_dir
  none                        .525   .916
  agree (line -> target)      .935   .968
  line_to_foil                .095   .688
  foil_side_line_to_target    .325   .907
  foil_side_line_to_foil      .021   .661
  hand_to_foil_line_to_target .202   .529   (here "foil_choice" = the line's object; no scoring bug)
-> Base: a drawn line dominates the hand ~90% of the time, except when the fingertip sits next to the foil,
   where proximity still beats a correct line (.33). After direction training the hand beats a conflicting
   line ~2/3 of the time. Tag tracks behaviour in all conds (L22 for lora_dir).

## FOIL SWEEP, photo (9010713 base, 9010714 lora_dir)   hand_target_acc base -> lora_dir
  gap 110 .078 -> .943 | gap 170 .108 -> .939 | gap 240 .180 -> .912     (gaps 40/70: no valid scenes)
  angle 20 (n=59) .610 -> .627 | 30 .478 -> .750 | 45 .415 -> .807 | 60 .419 -> .884   (angle 10: n=3)
-> Base: distance from the foil barely matters (foil wins 92% -> 82%), and LARGER angular separation hurts
   (it is the fingertip's neighbour that wins, not a direction). After FT: gap no longer matters and accuracy
   rises with angular separation, the human-like pattern (cf. MacLean & Hare 2015); near-collinear foils
   (20 deg) stay unresolved. Small-angle bins are under-sampled; need a balanced angle sweep.

## 7B DIRECTION TRAINING 4k (8999197): undertrained, shortcut
  train acc .43/.56/.68/.715 at 1-4k (8B was .935).  photo before -> after: far .442 -> .642; foil_side .203 ->
  .941; wide .143 -> .899; near .761 -> .513; touch .922 -> .418 (below chance). Same on cartoon/arrow.
-> 7B learned "avoid the object next to the fingertip" rather than direction. Next: 8k samples (8B's 4k->8k
   fixed its gaps), and an lr 2e-4 variant.

## 7B RAYSWEEP (8996257 photo, 8996258 arrow), base
  photo acc: none .448, f25 .518, f50 .592, f75 .675, edge .791, full .785, wrong .203
  partial rays: end nearest target .66-.76, end nearest the other object .43-.48 (chance)
  arrow: end nearest target .76-.79, nearest other .37-.40; full .658 < edge .703
-> Replicates the 8B endpoint-proximity result on a second model family member: the model reads the drawn
   line's END POINT, not its direction.

## 7B FAR-ONLY LoRA (8995831, lora_r8, 4k): train acc .515/.655/.815/.90
  photo far .448 -> .853 (held-out .858); foil_side .205 -> .294; near .771 -> .887
  cartoon far .437 -> .895, foil_side .157 -> .258; arrow far .535 -> .776, foil_side .161 -> .121
-> Same as 8B: far-only training fixes far but leaves the proximity shortcut (foil_side ~.29). Near is kept
   (unlike 7B ft_dir, which collapsed near/touch).
## REACH ACROSS SCALE (Qwen3-VL 2B/4B/32B; acc; foil_side median LD)
            far    near   touch  foil_side
  2B photo  .536   .867   .957   .083 (-4.75)      2B arrow  .562 .960 .983 .159 (-12.8)
  4B photo  .594   .894   .988   .041 (-16.1)      4B arrow  .659 .992 .999 .094 (-22.0)
  8B photo  .576   .846   .965   .08-.09
  32B photo .642   .927   .999   .030 (-10.6)
-> Scale does not fix it: far rises slowly (.54 -> .64) while the fingertip-proximity pull gets STRONGER
   (foil_side .08 -> .03). Order bias at 4B/32B photo (pick-first .66-.69; balanced acc ~1 pt lower).
## SCC submitted 2026-11-29 (patches 12+13): 7B dir8k 9023068, dir8k lr2e-4 9023069; 8B tpD8 9023070/71;
   LoReFT R1-R6 9023072-77; regionpatch photo 9023078, arrow 9023079; multichoice smoke 9023067, base
   9023080/81 (held), D8 9023082/83 (held); YouRefIt dir8k r0/r1 9023084/85. r2_proximity step 0 failed on a
   zero-length arm ray -> fixed 2f00f73 (patch 14).

## REAL PHOTOS: YouRefIt wrist proximity vs arm direction, base 8B (r2_proximity on existing R0/R1; patch 14)
R1 (1000 same-scene pairs, 2-choice, 1999 frames with an arm ray), acc [95% scene bootstrap]:
  nearest-to-wrist = target, arm-angle nearest = target   n=668  .777 [.725,.823]
  nearest-to-wrist = target, angle says other             n=331  .831 [.783,.873]
  nearest-to-wrist = other,  angle says target            n=568  .607 [.552,.663]   <- real-photo "foil_side"
  nearest-to-wrist = other,  angle says other             n=432  .722 [.654,.789]
  distance_target .795 vs distance_other .657;  angle_target .699 vs angle_other .769
  standardised logistic: edge-distance diff 0.474 [0.312,0.650]; angle diff 0.009 [-0.097,0.144]
R0 grounding (model outputs a point), gesture-only prompt (no sentence): hit .266; 913 wrong points:
  .926 land closer to the wrist than the target; .859 fall SHORT of the target along the arm ray
  (projection -152 px); wrist->pred 439 vs wrist->target 598. With the sentence ("both"): hit .771; wrong
  points still .725 closer to the wrist, .688 short.
-> The proximity shortcut holds on real photos: choices follow which object is nearest the hand (coef .47),
   and grounding errors land between the hand and the target. CAVEAT: the arm direction here is the
   elbow->wrist keypoint ray (Keypoint R-CNN, 2-D), a noisy proxy for the finger direction; "angle has no
   effect" (and angle_other > angle_target) may partly be measurement noise. The distance effect is robust
   to that. Pending: same analysis with the direction LoRA (9023084/85).

## SCC queue 2026-11-30: jobs sat qw for hours. Cause: negative qsub -p (-20..-200) used for ordering;
   ppri<0 ranks behind ~2.7k ppri-0 jobs. qalter -p 0 is denied for non-operators (users can only lower).
   Memory requests cut 80G->48G (A40/L40S/A6000 eligible) and h_rt cut on inference jobs; then the
   3 highest-ppri jobs started 00:40. Fix for future: never use negative -p; order with -hold_jid.
   Dry-run resubmit script on SCC: jobs/resubmit_p0_20261130.sh (not run).

## LoReFT R2 (rank 1, L12-21, image+text, 4k samples, lr 1e-3) 9023073 -- FAILED TO LEARN
   train acc .53 -> .47, loss plateau ~.73 (ln2 = .693). After: every cond/cue at chance
   (photo far .502, foil_side .523, near .501, touch .496; arrow .48), median LD ~0.
   NB it moved base far .576 -> .50 and foil_side .08 -> .52: the edit flattens both choices
   (hedging optimum), it does not encode direction. Read as: direction is not a rank-1 residual
   edit at L12-21 -- PENDING R1 (rank 4) as the sanity check that the ReFT code can learn at all.
   reft.pt is 1.34 GB (~20 d x d fp32 buffers from the orthogonal parametrization); harmless, fix later.

## Tag probe with lora_dir8k, photo (9023070; gesture_tagprobe/photo_rays_ft_dir8k.json)
   tag_acc L16/L18/L20/L22/L24 (behaviour):
     far        .55 .58 .60 | .98 .96   (.987)      foil_side  .39 .29 .02 | .91 .65   (.994)
     near       .69 .76 .94 | .98 .99   (.980)      touch      .81 .88 .98 | .96 .98   (.952)
     ray_wrong  .33 .33 .41 | .86 .81   (.909)
   tag_mean jumps at L22 (far 6.7 -> 218; foil_side -41 -> 104).
-> REPLICATES the 4k-adapter result with a better-trained adapter: through L20 the tag still points at the
   FOIL on foil_side (.02); the correct tag appears abruptly at L22 with a ~30x larger tag projection. The
   adapter does not remove the mid-layer proximity code; it overwrites it late. On foil_side the tag fades
   again by L24 (.65) while behaviour stays .99, so the answer is not carried by the tag alone (consistent
   with the tag being a minor causal route).

## LoReFT R1 (rank 4, L12-21, both, 8k, lr 1e-3) 9023072 -- ALSO FAILED (below chance, pick-first .55-.65)
   photo far/foil_side/near/touch .437/.437/.437/.456; arrow ~.44; train acc oscillates .36-.55, loss >= .78.
   => Treat R1+R2 as a SUSPECTED METHOD BUG, not a finding. Held R4-R6 (9023075-77); R3 text 9023074 was already running.
   Hypothesis: LoReFT grad scales with |h|; text route edits ALL non-image tokens incl. pre-image chat/system tokens
   (attention-sink massive activations) -> those dominate, edit damages the sink -> flat / positional answers.
   Patch 15 (12b993a): use_trivialization=False (reft.pt 1.34 GB was a 4096^2 'base' buffer per block),
   --text_scope after_image, --diag. Diagnostics D1-D4 (lr 1e-4/1e-3 x scope all/after_image, image-only).

## 7B (Qwen2.5-VL) direction LoRA, 8k samples, lr 2e-4 (9023069; qwen25vl-7b/gesture_ft/lora_dir8k_lr2)
   train acc .47 -> .96 by 5k steps.  After (photo all / seen / held-out):
     far .968/.974/.964  foil_side .979/.993/.969  near .990  touch .991  foil_side_wide .982
     cartoon far .982 foil .962 | arrow far .836 foil .696 fsw .719 (near/touch .99)
-> REPLICATES the 8B direction result on a second model family version: with enough training (higher lr) the
   7B learns direction, keeps near/touch, and held-out hands lose <1 pt. The earlier 7B 4k run (.715 train acc,
   "avoid the side object") was undertraining, not a model limit. Arrow transfer weaker than 8B (foil .70 vs .87).
   7B lora_dir8k at lr 1e-4 (9023068): train plateau ~.85; photo far .877 foil .953 near .897 touch .913 fsw .924;
   arrow far .695 foil .604. 5-10 pts below lr 2e-4 everywhere -> use lora_dir8k_lr2 as THE 7B direction adapter.
   Tag probe lora_dir8k, ARROW (9023071): same pattern. foil_side tag_acc L16/18/20/22/24 = .34/.20/.08/.84/.70
   (behav .871; mean L20 -75 -> L22 338); far .55/.62/.73/.96/.94 (behav .957). Tag projections 3-4x photo.
   -> Late (L22) overwrite of a mid-layer foil-aligned code holds for both cues.
   DIAG D2 (rank 4, lr 1e-3, text_scope after_image, both; 1600 samples = 200 upd) 9026023 -- BUG CONFIRMED + FIXED:
   resid norm at position 0 (first chat token, pre-image) = 13.7k (L12) / 14.1k (L21) vs median ~60-107
   (image span 4-787, text after image 788-811). scope=all put this attention sink inside the text route.
   With it excluded ReFT learns: train acc .52 -> .67 (still rising); after-eval photo far .70 foil .64
   near .69 touch .77 fsw .71 (held-out hands no worse than seen); arrow foil .51, near/touch .98.
   reft.pt 2.6 MB. => R1/R2 failures were the sink, not a finding. Rerun the R-series with after_image.
   DIAG D3 (lr 1e-4, after_image) 9026024: too slow at 200 upd (W-R .13 vs .69 for D2); train acc ~.56;
   photo far .55 foil .50 near .56 touch .62; arrow foil .28. -> lr 1e-3 for the rerun. NB both D2/D3 pull
   near/touch DOWN from base (.85/.97 -> D2 .69/.77) early in training; watch whether full-length runs recover it.
   DIAG D1 (lr 1e-4, scope ALL) 9026022: photo ~chance (.50-.55); grad norm 2-2.5x D3's (sink in route).
   D1 vs D3 is weak (both slow at 1e-4); the decisive contrast is R1 (1e-3, all: fails) vs D2 (1e-3, after_image: learns).
   RERUN submitted: F1-F6 = R1-R6 with --text_scope after_image, lr 1e-3, 8000 samples. R4-R6 (9023075-77) superseded, held.
   DIAG D4 (rank 4, lr 1e-3, IMAGE positions only, L12-21, 200 upd) 9026025 -- STRONG:
   train acc .56 -> .96 by 1600 samples; lowest grad norms of the four.
   photo far .960 foil .971 near .965 touch .964 fsw .970 (held-out hands .96-.98); cartoon .96-.98;
   arrow far .905 foil .48 fsw .57 near/touch 1.0 (arrow not a training cue).
-> A rank-4 edit confined to IMAGE tokens at L12-21 fixes direction for trained cues, keeps near/touch,
   generalises to held-out hands and to the wider gap, in 200 updates. So the direction information is
   available/repairable in a ~4-dim subspace of the image-token residual at mid layers (contrast: the LoRA's
   llD analysis put its foil_side fix at text positions). Text route (D2) learns slower/worse.
   Caveat: foil_side is a training condition; fsw and held-out hands are the generalisation tests.
   Full-length F4 (9026126) + F2 rank-1 will tell how low the rank can go.
   R3 OLD code (rank 4, text, scope all incl. sink, 4k) 9023074: photo far .615 foil .875 fsw .810 but near .460
   touch .324 (same on cartoon/arrow) -> learned "avoid the object next to the hand" (anti-proximity), the same
   wrong shortcut as the undertrained 7B LoRA. Not direction. Superseded by F3.
   F2 (FIXED: rank 1, lr 1e-3, after_image, L12-21, both, 8k) 9026124 -- RANK 1 SUFFICES:
   train acc .55 -> .95 by 2k, ~1.0 after. photo far .993 foil .994 near 1.000 touch .978 fsw .992 (held-out = seen);
   cartoon .98-.997; ARROW far .956 foil .934 near .946 touch .920 fsw .960 (arrow never trained);
   pick-first .515. reft.pt 676 KB.
-> 20 rank-1 input-dependent edits (10 layers x image/text) fix direction for all cues, BETTER cue transfer than
   any LoRA (8B dir8k arrow foil .865; 7B .70) or image-only D4 (.48). Earlier "rank 1 cannot" (R2) was the sink bug.
   Contrast with transplant (fixed mean delta) which failed: the fix must be input-conditioned, but is very low-dim.
   NEXT: what do the learned R directions read (geometry probe); does it transfer to YouRefIt (needs --reft in r0/r1).
   F3 (FIXED: rank 4, TEXT only, after_image ~24 tokens, L12-21, 8k) 9026125: photo far .979 foil .997 near .984
   touch .973 fsw .997 (held-out ~= seen); cartoon .99-1.0; arrow far .91 foil .93 near .84 touch .76 fsw .98.
-> Editing ONLY the query/answer-prefix tokens (image tokens untouched) also solves direction. With D4 (image only
   also solves photo/cartoon) => the direction info is already in the image-token residuals and is readable by the
   text positions; the base model's failure is in how the readout uses it, not in missing visual information.
   Old scope-all text run (sink included) learned anti-proximity instead -- the sink was the whole difference.
   I1 (rank 1, IMAGE only, L12-21, 200 upd) 9026148: train ~.58 at end; photo far .58 foil .53 near .66 touch .74.
   INCONCLUSIVE (budget): F2 rank 1 was also only .55 at 1000 samples and solved it by 2000. Need an 8k image-only
   rank-1 run before claiming "image route needs rank > 1".
   I2 (rank 4, image, L4-11, 200 upd) 9026149: photo far .56 foil .86 fsw .85 near .54 touch .64; arrow foil .52.
   -> early layers at this budget learn the anti-proximity shortcut (foil high, near/far ~chance), not direction;
   L12-21 (D4) gets real direction in the same budget. Still rising at the end, so "slower" not "cannot".
   I3 (rank 4, image, L12-14 only, 200 upd) 9026150: photo far .79 foil .76 near .82 touch .87 fsw .82 (balanced,
   still rising; train .83); arrow foil .36. -> 3 layers at L12-14 already give real direction (no anti-proximity skew).
   F4 (FIXED: rank 4, IMAGE only, L12-21, 8k) 9026126: photo far .998 foil .999 near .998 touch .993 fsw .994
   (held-out .989-.997); cartoon .99-1.0; ARROW far .970 foil .664 fsw .699 near/touch 1.0.
-> DISSOCIATION: image-route edits fix the trained (hand) cues perfectly but transfer to arrows only partially
   (foil .66, same as the LoRAs); text-route edits (F2 .93 / F3 .93 arrow foil) transfer across cues.
   Reading: the image edit is cue-specific (re-encodes hand pixels; trained on photo+cartoon only), the readout
   edit at the query/answer tokens is cue-general ("use the direction, not the nearest object").
   F6 (FIXED: rank 4, both, L12-17 only, 8k) 9026128: slower start (train .50@1k, .95@4k); photo far .998 foil .994
   near .996 touch .949 fsw .987; cartoon ~1.0; arrow foil .809 fsw .847. -> L12-17 suffice for trained cues; arrow
   transfer sits between image-only (.66) and L12-21 both/text (.93): L18-21 adds part of the cue-general readout fix.
   I4 (rank 4, image, L15-17, 200 upd) 9026151: photo far .63 foil .56 near .72 touch .84 fsw .57 (train .62).
   -> weaker than L12-14 (.76-.87) at equal budget; image-route editability peaks at L12-14. (Short-budget caveat.)
   F1 (FIXED: rank 4, both, L12-21, 8k) 9026123: photo .987-.994, cartoon ~1.0, arrow far .975 foil .884 fsw .929.
   SUMMARY arrow foil / fsw (cue never trained): F2 r1 both .93/.96 | F3 text .93/.98 | F1 r4 both .88/.93 |
   F6 L12-17 .81/.85 | F4 image .66/.70 | LoRA 8B dir8k .865 foil. All F-runs ~perfect on photo/cartoon.

## REAL PHOTOS with the rank-1 ReFT (F2) -- YouRefIt R1, 1000 pairs (9026353; r2 on base R0 rows)
   acc .726 -> .743; pair_follows_cue .824 -> .870; person-masked acc .595 -> .560 (less prior-driven).
   2x2 acc (wrist-nearest x arm-angle-nearest), base -> F2:
     dist=target, angle=target  .777 -> .719      dist=target, angle=other .831 -> .616
     dist=other,  angle=target  .607 -> .787  <-  dist=other,  angle=other .722 -> .817
   standardised logistic: edge-distance diff +.474 [.31,.65] -> -.313 [-.49,-.15];
                          arm-angle diff     +.009 [-.10,.14] -> +.334 [.20,.50]
-> A rank-1 edit learned ONLY on synthetic composites, with a different prompt format, changes the decision rule
   on real photos: arm direction goes from no effect to a significant predictor, and the key "hand near the other
   object but arm points at the target" cell rises .61 -> .79. It OVERCORRECTS: the distance coefficient turns
   negative (some anti-proximity), so overall acc only +1.7 pts (in real photos the nearest object is often right).
   Caveats: arm ray = elbow->wrist keypoints (noisy finger proxy); prompt mismatch (forced prefix vs A/B).
   Real photos with IMAGE-only ReFT D4 (200 upd) 9026354: acc .752; 2x2 dist=other&angle=target .665 (base .607);
   logistic edge +.314 [.16,.46], angle +.060 [-.06,.20] -> still proximity-driven (base +.47/.01).
   => On real photos the switch to arm direction comes from the TEXT/readout route (F2), not the image route --
   same dissociation as arrows. Caveat: D4 is a short run; F4 (full image-only) and F3/F5 (text-only) queued for R1.
   F5 (rank 4, TEXT only, L18-21, 8k) 9026127: photo .957-.986, cartoon .98-.99, arrow foil .875 fsw .926.
   -> 4 text layers at L18-21 nearly match text L12-21 (F3) and keep cue transfer: the readout fix lives at L18-21
   on the query/answer tokens (where the tag flips at L22 in the LoRA probe).
   I6 (rank 4, IMAGE, L22-29, 200 upd) 9026153: no learning (photo .44-.55, train ~.5). -> by L22 the answer no longer
   reads the image tokens; image-route edits must land by ~L12-17. Fits the readout fix sitting on text tokens L18-21.
   YouRefIt R1 transfer queued: F4 9026716, F3 9026717, F5 9026718. LoRA dir8k r0/r1 (9023084/85) started.
   I5 (rank 4, IMAGE, L18-21, 200 upd) 9026152: photo foil .97 fsw .93 but far .60 near .59 touch .58 -> the
   anti-proximity shortcut again (as L4-11), not direction. Image-only sweep at 200 upd: ONLY L12-14 learns balanced
   direction (.76-.87); L4-11 and L18-21 learn "avoid the near object"; L22-29 nothing; full L12-21 .96.
   (Reading "foil_side high, near low" as a separate foil-rejection component is not supported -- it is the shortcut.)
   Real photos with full IMAGE-only ReFT F4 (9026716): acc .753; 2x2 all cells .74-.79 (dist=other&angle=target .739);
   logistic edge -.059 [-.22,.10] (proximity bias GONE), angle +.192 [.07,.32] (significant).
   CORRECTION to the D4 reading above: with full training the image route also removes the proximity bias on real
   photos and adds an arm-direction effect. Graded, not all-or-none: edge/angle base +.47/.01 | D4 +.31/.06 |
   F4 -.06/+.19 | F2 -.31/+.33. Image+text (F2) strongest; arrows show the larger image-vs-text gap.
   Real photos with LoRA lora_dir8k, R1 (9023085): acc .770 (base .726), both_correct .566, pair_follows_cue .873,
   person-masked acc .560 / masked follows .564 (base .595/.692). Best real-photo acc so far. r2 pending R0 (9023084).
   Real photos with TEXT-only L18-21 ReFT F5 (9026718): acc .742; logistic edge +.044 [-.11,.19], angle +.012 [-.10,.15]
   -> removes the proximity bias but adds NO arm-direction effect. Table edge/angle: base +.47/.01 | D4 +.31/.06 |
   F5 +.04/.01 | F4 -.06/+.19 | F2 -.31/+.33.
   CONFOUND: text-route edits act on the after-image tokens they were trained on (forced-prefix prompt); the YouRefIt
   R1 prompt is A/B with different tokens, so real-photo results under-test the text route. The arrow test used the
   training prompt. Fix if it matters: rerun YouRefIt R1 with the forced-prefix two-name prompt (as in training).
   Real photos with TEXT-only L12-21 ReFT F3 (9026717, A/B prompt): acc .754; edge -.271 [-.44,-.12], angle +.261 [.12,.43].
   A/B-prompt table edge/angle/acc: base +.47/.01/.726 | D4 +.31/.06/.752 | F5 (text L18-21) +.04/.01/.742 |
   F4 (image) -.06/+.19/.753 | F3 (text L12-21) -.27/+.26/.754 | F2 (both r1) -.31/+.33/.743.
-> Text-only edits with L12-17 included switch real-photo decisions to arm direction (F3 ~ F2) even under the
   mismatched prompt; text L18-21 alone only removes the proximity bias. So on real photos, the arm-direction
   readout needs the text positions at L12-17 (where they gather from the image), not just the late layers.
   Overall acc gains stay small (+2-3 pts): the edits trade proximity for direction; real-photo proximity is often right.
   Gesture-prompt rerun (patch 17) pending.
   GESTURE-PROMPT real photos (patch 17+18; "Is the hand pointing at the X or the Y?" + forced prefix, names
   article-stripped/lowercased; 2/1000 first-token collisions). Base 9026818: acc .701, pair_follows .812;
   edge +.455 [.32,.61], angle -.027 [-.15,.11]; key cell dist=other&angle=target .583.
   -> proximity shortcut is prompt-independent (A/B base +.47/.01). Adapter runs 9026819-23 pending.

2026-11-30 afternoon (SCC report 12:58). Termination check: the email-killed job was the OnDemand desktop
   (463088, 1 slot, 230% CPU from VS Code + Claude + a CPU r2 run). All 40 SGE gesture jobs since 9023075:
   failed=0, exit 0, none near h_rt. Lost: the SCC watcher and the in-progress r2 run for y8g_*. Rerun r2 as a batch job
   or with OMP/MKL/OPENBLAS_NUM_THREADS=1; request >=4 cores for the desktop.
   F7 9026427 (rank 1, IMAGE only, L12-21, 8k): photo .99-1.0 (held-out = seen), cartoon 1.0, arrow far .954
   near .996 touch .998, foil .699, fsw .748. -> rank-1 image edits solve photo/cartoon (I1 was just too short),
   but arrow foil stays ~.70, the same image-route signature as F4. Text positions are needed for cue transfer.
   y8g_* (gesture prompt, n 1000; acc/both/follows/masked_acc/masked_follows): base .701/.431/.812/.558/.603 |
   dir8k .731/.489/.835/.510/.508 | F2 .697/.430/.835/.501/.496 | F3 .662/.376/.789/.512/.508 |
   F4 .737/.500/.857/.561/.578 | F5 .710/.462/.820/.510/.534. Acc changes are small (-4..+3.5 pts); every
   adapter pulls person-masked follows toward chance (.50-.58 vs base .60), so less scene/text prior. r2 edge/angle
   pending (needed to compare against the A/B-prompt table).
   REGION PATCHING photo 9023078 (209 pairs; median frac restored, clean->corrupt): TIP .21-.26 at L0-14, .165 L16,
   .131 L18, .025 L20, 0 L22+; HAND .12-.15 -> 0 by L20; FOIL/TARGET ~0; RANDOM ~.01; NAMES <=.05.
   TEXT_PREFIX 0 to L12, .043 L16, .115 L18, .372 L20, .648 L22, .919 L24, 1.0 by L34. corrupt->clean mirrors it.
   -> The decision lives at the fingertip/hand image tokens up to ~L18, then moves to the text prefix L18-24.
   Object-region patches carry ~0: no evidence that the gesture is written into the target object's tokens (Q1:
   no object-position ID at image positions). Caveat: causal raster order, so objects earlier than the hand can't
   attend to it. The window matches ReFT (image edits work <=L17, nothing works at L22+) and the tag probe flip at L22.
   MULTICHOICE (n-way over all scene objects; target/tip-nearest/other). Base 8B photo nway foil_side
   .032/.786/.182 (rank 3.61), fsw .052/.653/.296; far .203/.553; arrow foil_side .021/.837.
   -> Open-ended, base picks the object nearest the tip, not the one pointed at (strongest Q3 evidence so far).
   dir8k LoRA photo nway foil_side .431/.014/.556, fsw .477/.012/.511, far .602/.219.
   -> The LoRA removes the nearest-tip choice but reaches the target only ~45-60%; "other" absorbs the rest. In open
   choice it behaves partly as "not the nearest", not as full ray-following. Free-format parse caveat (synonyms count
   as other). The adapters' direction learning should be tested n-way, not only 2-way.
   y8_dir8k_r0 9023084: lang_mask acc .751 (n 1251); r2 with dir8k R0 pending.
   Queue: rp arrow 9023079 and mcD8 arrow 9023083 qw; 8995769-71 and 8995777 qw; 9023075-77 hqw.
   ru_* 9024989-92 (patchscopes) were released to qw by someone other than this session or the SCC session.
   R2 for the GESTURE-PROMPT runs (base R0; standardized logit edge / angle [95% CI]; cells dT&aT/dT&aO/dO&aT/dO&aO):
   base +.455 [.32,.61] / -.027 [-.15,.11]   .757/.819/.583/.678
   dir8k -.517 [-.75,-.29] / +.389 [.21,.61]   .695/.538/.817/.819
   F2 (both r1) -.666 [-.85,-.51] / +.443 [.32,.59]   .642/.459/.836/.780
   F5 (text L18-21) -.301 [-.47,-.15] / +.210 [.09,.35]   .669/.634/.732/.799
   F3 (text L12-21) -.322 [-.53,-.12] / +.078 [-.07,.25] ns   .602/.580/.690/.782
   F4 (image) +.152 [-.01,.31] / +.085 [-.04,.22] both ns   .759/.761/.694/.738
   -> Under the matched prompt, the synthetic-trained edits flip real-photo choices from proximity to arm
   direction: F2 (rank 1, image+text) and the dir8k LoRA are strongest. F5 now shows an angle effect (A/B +.01), so the
   prompt mismatch hid it. F4 image-only is weak and prompt-sensitive (A/B -.06/+.19). F3 weakens under the matched
   prompt (A/B -.27/+.26); unexplained, possibly the L12-17 text positions interact with the A/B tokens.
   Accuracy stays flat because the edits gain where distance and angle disagree (dO&aT .58 -> .82-.84) but lose where
   both point at the target (dT&aT .76 -> .64-.70): a trade, not a net gain. Suggests a direction readout weaker than the
   base's proximity readout, combined with suppression of proximity.
   dir8k with A/B prompt + dir8k R0: edge -.257 [-.42,-.10], angle +.337 [.20,.51]; cells .760/.662/.790/.840.
   R0 (free pointing coordinate) dir8k vs base: gesture hit .225 vs .266, wrong-closer-to-wrist .854 vs .926, short of
   target .889 vs .859; both-cue hit .735 vs .771. -> The 2-way naming LoRA does not transfer to coordinate output:
   generated points still fall short along the arm, near the wrist (the proximity shortcut in another output format).
   RESUBMITTED at -p 0 (user qdel'd the negative-priority copies): rp_arrow 9036644, mcD8_arrow 9036645,
   32B reach 9036646, 7B amplify 9036647-49 (40G as originals; 32B 80G). R4-R6 cancelled, not resubmitted.
   MULTICHOICE dir8k ARROW 9036645 (nway target/tipnear/other; base 9023081 -> D8):
   foil_side .021/.837/.142 -> .253/.209/.538 | fsw .041/.818/.141 -> .381/.088/.532 | far .291/.650 -> .587/.398
   (target when tip-nearest != target .126 -> .504) | near .961 -> .911 | touch .984 -> .897. Free: foil .024/.523 ->
   .170/.182. -> As on photo: the LoRA removes most of the nearest-object pull on the untrained arrow too, but about half
   goes to "other". In open choice it is partly "not the nearest", not full ray-following.
   R2 EXAMPLES (patch 19, r2_examples.py; PNGs on SCC results_scaled/qwen3vl-8b/r2_examples/{g_base,g_reftF2}).
   Cell n/right/wrong base: dT_aT 668/506/162, dT_aO 331/271/60, dO_aT 568/331/237, dO_aO 432/293/139;
   F2: 668/429/239, 331/152/179, 568/475/93, 432/337/95. Clean base failure: brush vs cup (arm 21 vs 58 deg at the
   brush, wrist 306 px from the cup vs 579) -> answered cup. F2 successes in the dO_aT cell: stool vs bag (1 vs 59 deg),
   paper box vs chair (36 vs 85). CAVEAT seen in the frames: many cells are set by near-ties (93 vs 90 deg, 294 vs
   295 px), many arm angles are > 60 deg to both objects (the ray aims at neither), and the wrist sometimes lies inside
   the other object's box. -> Rerun r2 on a "clear pointing" subset (min angle < 30 deg, angle gap > 20 deg) as a
   robustness check on the direction coefficient.
   32B REACH ARROW 9036646 (acc / median LD): far .763 / 8.25 (8B .712), near .999, touch .999, far on the foil_side set
   .653 (8B .612), foil_side .070 / -14.0 (8B .055). -> Scale adds 2-5 pts to far; the pull toward the object nearest the
   tip is unchanged at 32B for the arrow (photo 32B foil_side .030).
   RAY QUALITY: the user spotted wrong hand lines in the example frames. The ray is Keypoint R-CNN elbow->wrist with a
   GT-free arm heuristic. Until now it was not validated except for the zero-length guard. From the base cells, the ray
   is closer to the target than to the other object in only 1236/1999 = 62% of frames, although every person points
   at the target, so the ray is wrong (or uninformative) in ~38%. Patch 20: r2_proximity gets a ray_audit and
   symmetric quality filters (single person, no fallback arm, min ray length, clear pointing: within X deg of one
   object and a gap >= Y deg).
   RAY AUDIT (patch 20): elbow->wrist ray vs ground truth (n 1999): median angle to target 71 deg; within 15 deg .18,
   within 30 deg .28, beyond 60 deg .59; closer to target than other .62. Contact sheets (r2_examples/ray_audit_sheet_*):
   ~half the rays come from the arm hanging at the side -> pointing_arm() picks the wrong arm. people_test.json lacks
   n_people/arm_score (made before those fields existed), so the single-person/no-fallback filters were no-ops.
   Clear-ray subset (ray within 30 deg of one object, gap >= 20 deg; 542 frames), edge / angle:
   base +.60 [.36,.84] / -.02 [-.24,.21]; F2 -.73 / +.62 [.40,.87]; dir8k -.49 / +.69 [.37,1.06] (dT_aO only n=37).
   -> The conclusions survive and get stronger on clean rays: the base model ignores direction even when the ray is
   good; the edits follow it more. But the arm detector is poor; any real-photo direction claim needs a better
   pointing estimate (re-run r_people with fixed arm choice / whole-body pose) or causal image edits (object paste next
   to the hand), which the user prefers over the regression.
   CORRECTION: the nearness measure also uses the chosen arm's wrist, so with ~half the arms wrong it is compromised too.
   All real-photo geometry (regression, 2x2, R0 "closer to wrist") is pending re-verification. Keypoint-free real-photo
   results stand: acc .70-.77, pair_follows .81-.87, masked .56-.60.
   7B AMPLIFY CARTOON 9036647 (n 812): base .438; centred readout L16/L18 .520/.521; amp best .483 (L18 a10, but
   pick-first-named .81); centred amp <= .467; random .435-.441. Uncentred readout = first-named ~100%.
   -> As in 8B: amplifying the name tag adds at most +2-4 pts over random directions. Closed.
   7B AMPLIFY ARROW 9036648: base .539; centred readout L18 .570 (best); amp/ampc within +-1.5 pts of random. 
   7B AMPLIFY PHOTO with arrow dirs 9036649: base .448; best amp .490 (L18 a30, first-named .83); centred readout <= .50.
   -> 7B amplification closed for all cues; the name tag is not a usable lever in either model.
   B5 (steps A-D) scripts committed (024c7cf), smoke-tested on 2B; SCC submission awaits the user (auto-mode blocked the
   relay). rp_arrow 9036644 h_rt 8h (photo took 7.7h): risk of hitting the limit at ~01:38.

## 2026-12-01 morning: B5 status
- The B5 instructions (patch 21 + 9 jobs + optional gaze-heads) were sent to the SCC session batchjob-gesture_interp at ~01:30.
  That session stayed offline all night (hourly checks 02:39-07:38), so the message is still queued and NO B5 job was submitted.
- rp_arrow 9036644 status unknown (h_rt risk ~01:38); needs checking on SCC.
- Next: reconnect the SCC session. Knockout (8h) and tip probe (4h) can finish today; head patching needs ~16h.

## 2026-12-01: B5 submitted (patch 21 md5 f16f7045 verified on SCC; applied uncommitted in deixis_wt)
48G, gpu_c 8.0, 1 GPU, 4 slots, -p 0; args as rp_photo; out /projectnb/bu-mlb/vishnuav/deixis/results_gesture.
- Head patching (16h, can't use *-pub 12h queues; resumes from JSON): 9053742 hp_photo_pre, 9053743 hp_photo_aft, 9053744 hp_arrow_pre
- Knockout (8h): 9053745 ko_photo, 9053746 ko_arrow, 9053747 ko_photo_7b
- Tip probe (4h): 9053748 tp_photo, 9053749 tp_cartoon, 9053750 tp_arrow
- Gaze-heads (B'): not run; SCC is asking the user directly.
- rp_arrow 9036644 hit h_rt at 01:37:59 (scene 29/40); partial arrow.json = 25 scenes (45360 rows). Asked for its summary,
  plus a separate job for the remaining 15 scenes only if it can run without overwriting.
Advisor meeting (Harry) Thu 2026-12-03 17:00.

## 2026-12-01: rp_arrow partial result (25 scenes, 100-124; 180 pairs)
Backup gesture_regionpatch/arrow_partial25.json. Remaining scenes 125-139 run as 9053765 (out_tag _s125, h_rt 12h); merge rows after.
Median restored fraction by layer:
- sufficiency (clean->corrupt): TIP .09-.11 at L0-14, .04 at L18, 0 from L22; HAND .06-.08 to L12, 0 from L20;
  TEXT_PREFIX 0 to L14, .07 L18, .24 L20, .59 L22, .89 L24, .95+ from L26; NAMES peak .05 at L20-22; FOIL/TARGET 0; RANDOM <=.01.
- necessity (corrupt->clean): TIP .06-.09 to L10, 0 from L22; HAND .06-.10 to L12; TEXT_PREFIX .15 L18, .39 L20, .77 L22, .94 L24;
  NAMES peak .11 at L20-22; FOIL/TARGET/RANDOM 0.
Interpretation: replicates photo (prefix .37/.65/.92 at L20/22/24) with a non-hand cue. The cue lives in the gesture tokens
(tip + hand/arrow body) up to ~L16-18, then moves into the text prefix at L20-24. Object-box tokens carry none of it at any
layer, so the gesture is not written onto the pointed-at object (consistent with Q1: no object-ID binding). Per-token shares
are smaller than photo's (spread over more arrow tokens); the hand-off layer is cue-independent.
Status: preliminary (25/40 scenes); final after 9053765 merges.
Photo comparison (from photo.json): TIP suff .20-.26 (L0-14) vs arrow .09-.11; TIP nec .16-.20 vs .06-.09; HAND suff .12-.15 vs .06-.08;
TEXT_PREFIX about the same (photo .37/.65/.92 suff at L20/22/24). Arrow's per-region effect in the image is about half of photo's;
the text-prefix hand-off layer is identical across cues.

## 2026-12-01/02: B5 results, part 1 (Qwen3-VL-8B, photo unless noted)
### A+B head patching (9053742 prefix, 9053743 after_image; the same 60 pairs; filter 50, pose 18)
- Single heads: the best are 22:10 (.30-.33), 19:21 (.19-.33), 18:15 (.15-.29), 23:26 (.24); nothing above .04 before L15.
- Top-10 (aft: 22:10, 19:21, 18:15, 22:11, 23:26, 17:4, 21:18, 23:30, 21:11, 25:12; prefix list shares 9 of 10):
  joint restored .93 / induced .95 (aft), .86 / .92 (prefix). Matched random heads in the same layers: .02-.15. Any-random: -.28 to -.38.
- All heads in a layer patched together are often smaller than the best single head, or negative (L22 .03-.08, L25 -.18, L28 -.15):
  heads in the same layer push in opposite directions.
- Step B attention from prefix queries: 18:15 attends to the TIP (.14 clean / .12 corrupt vs target .006, foil .005-.015), so it is a
  tip reader. 22:10 and 19:21 put <=.003 on every image region, so they are downstream movers that read from text positions.
  Proposed circuit: tip reader (18:15, also 22:11/23:30 weakly) at L17-19 -> movers (22:10, 23:26, 21:18) write into the answer prefix
  at L21-23; this matches region patching (prefix takes over at L20-24).
- CAVEAT: the top-10 were chosen and scored on the same 60 pairs (selection bias). A held-out test is needed: --eval_heads on new scenes.
- Transformers warned that output_attentions needs eager; the script sets the text layers to eager and its assert passed.

### C knockout: 9053745 FAILED its self-check (empty knockout -6.375 vs native -6.625; a bf16 kernel difference, not a masking bug).
9053746/47 held by SCC. Fix: every text layer now uses the explicit-mask SDPA path (baselines included), so the knockout and
baseline share a kernel; the self-check requires empty = baseline (<1e-3) and explicit vs native within max(.5, .1*gap).

### D fingertip probe (9053748-50; 400 pairs each; corrupt near = foil .9875, clean near = target .29)
- Retrieval (corrupt; the fingertip token's nearest object representation): foil .38 -> .94 at L24 (photo), .34 -> .88 (cartoon),
  .46 -> .90 at L22 (arrow); target -> 0 by L22-24. Then it relaxes to .63-.70 by L34. Chance = .20.
- Clean images: near .33 -> .55 (L22), target ~.22-.28 (about chance), so the tip token tracks proximity, not the pointed-at object,
  even when the hand points correctly.
- Direction is decodable throughout: HAND dir R2 .70-.81 (photo), .81-.92 (cartoon), .76-.93 (arrow); TIP dir up to .88-.93;
  TIP->target offset R2 .77-.85 from L0.
- Reading: the direction information is present in the image tokens at every layer, but the tip tokens become more and more like the
  nearest object up to L22-24. Those are the layers where heads 22:10/23:26 move tip information into the prefix, so the model reads out
  "what is at the fingertip" rather than "what is along the ray". This is the proximity failure, located.
- CAVEAT: the target-offset R2 at L0 (.77) may come from the absolute tip position in the grid layout. Added a position-only control
  (cubic in tip x,y) to b5_tip_probe.py.

## 2026-12-02: B5 part 2
### Region patching, arrow, FINAL (40 scenes, 272 pairs; arrow_partial25 + arrow_s125 merged in memory)
- clean->corrupt: TIP .05-.08 (L0-16), 0 from L22; HAND .05-.06; TEXT_PREFIX .07 L18, .23 L20, .58 L22, .89 L24, .95+ from L26;
  NAMES at most .05; FOIL/TARGET 0; RANDOM <=.01.
- corrupt->clean: TIP peaks .12 at L6-8; HAND .12; TEXT_PREFIX .15/.40/.77/.93 at L18/20/22/24; NAMES peaks .11 at L22.
- Unchanged from the partial: the image share is about half of photo's, the hand-off is at L20-24, and object tokens carry nothing.

### Head patching, arrow prefix (9053744; 60 pairs; filter 36, pose 14)
- Top-10: 22:10, 23:26, 22:11, 21:18, 23:30, 21:11, 22:0, 25:12, 24:29, 30:7. Joint restored .87 / induced .92;
  matched random -.01 / .00; any random -.23 / -.35.
- 7 of 10 shared with photo prefix (21:11, 21:18, 22:10, 22:11, 23:26, 23:30, 25:12). Same best head per layer at L17-25 as photo.
- 18:15 still attends to the arrow tip (.15 / .14) but its patch effect is smaller (.086 vs .148). The L21-23 movers are shared across
  cues, so the mover stage is cue-general while the early read-in differs a little by cue.
- Same opposite-sign layers as photo (L25 -.16, L28 -.10).

### Pending: patch 22 (f83077f) applied on SCC.
Running: knockout 9061331 photo, 9053746 arrow, 9053747 photo 7B; held-out 9061332; photo heads on arrow 9061333;
tip-probe position control 9061334-36.

### C knockout, arrow (9053746; 80 pairs; median 16 TIP tokens). Self-check ok: empty -28.000 = base -28.000, native -27.875.
Median fixed / damage (fixed = corrupt moved toward clean; damage = clean moved toward corrupt):
- text|IMAGE: .42/.41 at L12-17, .32/.26 at L18-23, .57/.43 over all layers. Text reads the image at L12-23, and blocking it all is
  non-specific (it damages correct answers as much as it fixes wrong ones).
- text|TIP over all layers: .14/.06 (IQR of fixed [.04,.32]); acc_corrupt 0 -> .19, acc_clean stays .93. It acts mainly at L12-23
  (.05 + .06). text|HAND: .08/.01. FOIL / TARGET / RANDOM / last-token: about 0.
- question|IMAGE .39 vs prefix|IMAGE .15 over all layers: the question tokens do most of the image reading, then the prefix reads them
  (matches head patching aft > pre).
Reading: the fingertip read-in is specific (a 16-token disc does more than a size-matched random set, with little damage), but blocking
it only removes ~1/7 of the error. So the proximity signal reaches the text mostly by other routes (likely nearby image tokens that have
already mixed in tip information through image-token self-attention, or the hand). Follow-up --focus job (patch 23): TIP+HAND union,
a 2x-radius disc, and size-matched random.
For the story: the readout is causally located (head patching .87-.95), but the read-in is distributed over the image, not a
single-token bottleneck.

## 2026-12-02: B5 complete (all jobs exit 0; queue empty)
### Held-out head test
- photo heads on new scenes (9061332; scenes 300-312, n=60): top-10 restored .92 [.87,.99], induced .89 [.82,.99];
  matched random .04/.04; any random .14/.14 (that draw includes 27:18). Selection bias is small: the selection run gave .93/.95.
- photo heads on arrow (9061333; held-out scenes, n=60): restored .87 [.77,.91], induced .87 [.81,.94]; matched random .08/.06.
  => one 10-head set carries both cues: the readout circuit is cue-general.
### Tip probe position control (cubic in tip x,y; geometry only, so it is the same for all cues)
- target offset: position alone gives R2 .72 vs tokens .77-.85, so the "target offset" decoding is mostly position. WITHDRAW that as evidence.
- direction: position alone .46 vs TIP .88-.93, HAND .70-.93, so genuine.
- nearest-object offset: position alone ~0 vs TIP .28-.65, so genuine.
- Reruns reproduce (max |diff| .00-.035, bf16 on a different GPU).
=> Corrected claim: the tokens genuinely encode the pointing direction and the nearest object; the retrieval result (tip token
   converges on the foil, .88-.94 by L22-24) stands.
### Knockout, final (text queries; median fixed/damage over all layers; 80 pairs)
| model / cue | TIP (16 tok) | TIPHAND | TIPBIG (42 tok) | RANDOMBIG | FOIL | IMAGE (784) |
| 8B photo | .29/.07 | .33/.09 | .42/.15 | 0/0 | .06/-.02 | .64/.36 |
| 8B arrow | .13/.05 | .16/.06 | .28/.20 | 0/0 | .02/0 | .57/.43 |
| 7B photo | .16/.06 | (n/a) | (n/a) | 0/0 (RANDOM) | .22/-.14 | .72/.28 |
- 8B: the specific read is in L12-23, concentrated near the fingertip for photo (TIPBIG = 2/3 of the whole-image fix at less than half
  its damage); fix:damage about 4:1 for TIP/TIPHAND. Arrow is more spread out. Object boxes and size-matched random do nothing.
  The last token reads almost nothing from the image.
- 7B (Qwen2.5-VL): blocking text->image at L14-18 fixes .88 with .11 damage, which is very specific. The FOIL box is part of the error path
  (blocking it fixes .22 and helps clean); blocking TARGET hurts. So 7B reads object identity directly, unlike 8B.
- Self-checks: 8B photo base -6.375 vs native -6.625; arrow -28.0 vs -27.875; 7B -1.5 vs -1.5.

### Point-2 story after B5 (Qwen3-VL-8B)
1. Read-in (L12-23): question tokens attend to the image around the fingertip (head 18:15 attends .14 to the tip). It is causal and
   specific (tip-region knockout fixes .29-.42 of the error, fix:damage ~3-4:1) but not a single-token bottleneck.
2. What is read: by L22-24 the tip tokens represent the NEAREST object (retrieval .88-.94 foil in failure images; in correct images too),
   while the pointing direction stays linearly decodable in the hand/tip tokens (R2 .7-.93 vs .46 from position). The model has the
   ray but reads out proximity.
3. Readout (L17-25): a 10-head set moves this into the answer prefix; .87-.95 restored/induced, held-out .92/.89, transfers to arrow
   .87/.87; same-layer random heads ~.04. Heads in the same layer push in opposite directions.
4. Hand-off layer is cue-independent (region patching: prefix .23/.58/.89 at L20/22/24 for arrow; .37/.65/.92 photo).
Remaining for completeness: tie the rank-1 ReFT repair to these layers/heads; non-Qwen model; gaze-heads overlap (needs user OK on SCC).

## 2026-12-02: real photos, step 1: fingertip detection (r6, MediaPipe Hands; 9072281; YouRefIt test, 1251 frames)
- A hand was found in 1046 frames (.84).
- Index ray MCP->TIP: passes through the target box .63; within 15 deg .46, within 30 deg .65; median angle 16.7 deg.
  (PIP->TIP .62 / 19.0 deg; WRIST->TIP .60 / 18.9 deg.) The withdrawn Keypoint R-CNN elbow->wrist ray: within 15 deg .18, median 71 deg.
- SCC eyeballed the contact sheet: the HIT tiles start at the extended index finger and run through the target. In about half of
  the MISS tiles, the wrong hand (hanging at the side) was picked: max ext_score is the weak point, not the landmarks.
- 658 validated frames (the ray hits the target) are used to build the paste pairs. Selection uses the GT box (validation only).
- r7 full run 9072323 is on hold until the user approves a 1-pair preview (9072332). Extra preview 9072331 is held; qdel needs user OK.

## 2026-12-02 evening: real photos, step 2 (r8, mechanism transfer, Kang-style). Pasting (r7) dropped.
Paste pairs were dropped after two previews: the first used the wrong hand; the second was clean, but the target sat at the
fingertip (people point from close up), so the pasted object was not the nearest one. Pasting also looks artificial and
covers other objects. Hand selection (patch 26): 283 of 1251 frames, 2 ambiguous.
r8 smoke (9073139, n=3, so not conclusions): head 18:15 puts .14 of its attention on the fingertip disc vs .013 on a random
disc (22:11 .070 vs .003; 23:30 .055 vs .007); the tip knockout lowered LD in 3/3 frames and the random disc did not.
Caveats from SCC: with base answers mostly wrong, an ablation that shrinks |LD| shows up as a positive delta. The top heads
also cut LANGUAGE-prompt LD by about 10, so on real photos they may be general readout heads, not gesture-specific.
=> When the full run is in, analyse correct-base frames separately, and compare top vs matched on gesture minus language.
Full run 9073140 is queued.
### r8 FULL (9073140; 283 frames; base gesture acc .693; language acc .993)
- Attention: 18:15 fingertip .108 vs random disc .010; higher at the tip in 100% of frames (p 5e-48); 22:11 .049 vs .005 (97.5%);
  23:30 .047 vs .008 (94.7%).
- Fingertip knockout (text -> tip disc, L12-23): on base-correct frames (n=196) 11.2% flip vs 0.5% for the random disc;
  relative LD drop .148 vs .000; Wilcoxon p 1e-15. Acc .693 -> .650.
- 10 synthetic heads zero-ablated: 12.8% flip vs 0.5% matched and 1.0% any-random; relative drop .374 vs -.081 (p 1.7e-26).
  BUT on the language prompt the same heads cut LD by .347 (p 1e-42), with almost no flips (acc .993). So on real photos they
  are general answer/readout heads that pointing uses, not pointing-specific. Reword the claim accordingly.
- Proximity (observational): acc .814 when the target is nearer the fingertip (n 210) vs .342 when the other object is (n 73).
Conclusion: the fingertip read-in, its causal role and the proximity bias transfer to real photos (Kang-style transfer);
head specificity does not.

## 2026-12-02 night: does the ReFT fix transfer to real photos? Re-split of the EXISTING r1 runs by verified fingertip proximity (CPU only)
Frames with a verified hand (283), from the 1000 r1 test pairs: 294 target-nearer judgments, 108 other-nearer.
| run | prompt | target-nearer acc | other-nearer acc |
| base | "Is the hand pointing at the X or the Y?" | .769 | .407 |
| ReFT F2 (rank 1) | same | .752 | .713 |
| dir8k LoRA | same | .755 | .796 |
| F3 / F4 / F5 | same | .741 / .816 / .755 | .574 / .556 / .565 |
| base | A/B (as r8) | .830 | .472 |
| ReFT F2 | A/B | .816 | .657 |
| dir8k LoRA | A/B | .803 | .694 |
| D4 / F3 / F4 / F5 | A/B | .837/.813/.803/.803 | .481/.639/.583/.509 |
McNemar on other-nearer: F2 vs base 41 wrong->right / 8 right->wrong (p 2e-6, gesture prompt); A/B 27/7 (p 8e-4).
dir8k vs base 45/3 and 28/4. The p-values are optimistic: the 108 judgments come from fewer distinct frames (overlapping pairs, both orders).
=> The earlier "no change on real photos" (acc .70 -> .70) was DILUTION: in most real photos the target is also the nearest
object. Where the proximity failure actually occurs, the rank-1 edit (trained only on synthetic images) raises accuracy
.41 -> .71 without hurting target-nearer frames. The fix transfers.
r9 real-photo probe (patch 28) sent to SCC.

## r9 real-photo fingertip probe (9073315; 277 frames, 6 dropped for empty token groups; 206 target-nearer, 71 other-nearer; 192 correct, 85 wrong)
- The TIP token (fingertip disc minus tokens overlapping either box) is more similar to the NEARER object: .75 at L0, rising to
  .88-.89 at L20-24, then .79 at L34. Other-nearer frames: .66 at L0 -> .94 at L24. Other-nearer AND wrong (n 47): tip looks like
  the other object .77 at L0 -> .98 at L24.
- Correct vs wrong: tip~target .78-.83 when correct vs .37-.45 when wrong, mostly because wrong frames are other-nearer ones.
- Direction (index MCP->TIP): HAND R2 .67 at L0, peak .81 at L20; TIP peak .63 at L20, collapsing after L24 (.07 at L34).
  Fingertip position alone: R2 .04, so this is real direction information (unlike the synthetic target-offset decoding).
- CAVEAT: the L0 baseline is already .75 (and .66 for other-nearer): neighbouring image patches look alike (shared background,
  spatial autocorrelation). The mechanistic signal is the RISE with depth (.66 -> .94 for other-nearer; synthetic .38 -> .94),
  peaking at the L20-24 hand-off. A control (a disc at the same distance on the far side of each object) would tighten this.
- These CV splits used Python's per-process hash (not exactly reproducible); fixed in fc1d3fd for future runs.
Matches synthetic: the fingertip tokens converge on the nearest object by L20-24 while the direction stays decodable.

## 2026-12-02 night: real-photo follow-ups (patch 29)
- J2 r8_reftF2 (9073658): the F2 rank-1 ReFT on the SAME 283 r8 frames (one partner each, no repeats): gesture acc .693 -> .781;
  OTHER-NEARER .342 -> .658 (n 73 distinct photos); target-nearer .814 -> .824; language .993 -> .989. Confirms the
  re-split: the synthetic-trained edit transfers to real photos where the proximity error happens, at no cost elsewhere.
- J5 r10 nearer sheet (9073661): most other-nearer tiles are the intended case (pointing past a nearby object at a farther
  target). Label noise in 20 sampled other-nearer tiles: about 3 with a box-centre artefact (a large jacket box next to the
  body) and about 3 with probably misplaced cross-frame boxes (the camera may have moved). So roughly 15-30% noise in the
  other-nearer split; report it, and consider excluding by eye.
- J1 smoke OK (n 3; all new conditions run, base numbers identical). Full J1 queued; J3 mirror and J4 probe+ReFT queued.
- J3 r9_mirror (9073659): the main table reproduces the first run (crc32 split: TIP dir R2 at L20 .58; position-only .01).
  Distance control (n 126 frames where the mirrored disc stays inside the image): a disc equally far from the nearer object, on
  its other side and away from the hand, looks like the nearer object .63-.73 at every layer (flat); the fingertip disc .80-.88.
  Excess: +.13 at L0, +.20 to +.22 at L12-22, +.15 at L24, about +.12-.15 after.
  => On real photos most of "tip ~ nearer" is LOCALITY (neighbouring patches look alike). A fingertip-specific part exists from
  L0 and grows modestly through the read-in layers (+.13 -> +.22). This is weaker than the synthetic convergence (.38 -> .94 on a
  black background). Do NOT claim "the fingertip tokens become the nearest object" on real photos without this caveat;
  steering (J1) is the causal test.
- J4 r9_reftF2 (9073660): probe with the F2 edit applied. L0-L12 identical to base (the edit acts from L12: hook placement OK).
  F2 does NOT reduce "tip ~ nearer" (same or slightly higher: L26 .902 vs .859). It DOES keep the pointing direction decodable from
  the fingertip tokens in late layers: TIP dir R2 at L26 .47 vs .20 (base), L28 .41 vs .15, L34 .15 vs .04; HAND unchanged.
  => The fix works by keeping the direction signal alive at the fingertip into the readout layers, not by erasing the proximity
  signal. Consistent with the synthetic F3 result (text-only edits also fix it): the direction is present; the base model lets it
  decay after L24 while proximity dominates the readout.
- J1 r8_extra (9073657; 283 frames):
  * STEERING (layer 20, alpha 1; add mean(target box) - mean(other box) to the fingertip-disc tokens): acc .693 -> .731; fixes 14.9% of
    wrong frames; other-nearer .343 -> .425. Controls: random direction of the same norm (fix 2.3%) and the same vector at a random disc
    (fix 1.1%) do nothing. steer_tip vs randdir: Wilcoxon p 1.5e-15, McNemar 12 vs 1 (p .003). => CAUSAL on real photos: what the
    fingertip tokens carry drives the answer. The effect is small at alpha 1 (try larger alpha / several layers).
  * The 3 tip-reading heads alone: gesture dLD -1.1 (flip 6.6%) but language dLD -4.3, so NOT pointing-specific (like the top 10).
  * Fingertip knockout is gesture-specific: language ko_tip dLD -0.1 (flip 0.4%) vs gesture -1.5 (flip 11.2%).
  * Person masked: acc .629, other-nearer .603; flips 30% of correct and fixes 47% of wrong frames. Without the body/hand, answers
    move to the prior, and the proximity error largely disappears. The bias needs the gesture.
SUMMARY real photos: bias yes; fingertip read gesture-specific and causal (knockout + steering); direction present; fix transfers
(.34 -> .66) by keeping the direction alive late; heads general; tip~nearer probe mostly locality (+.13-.22 fingertip-specific).

## 2026-12-02 23:48: queue (cluster busy; nothing started)
Steer smoke 9075903, J6 9075904, J7 9075905, J8 headscan 9075906, J9 r11 9076274, J10 r8 7B 9076275, J11 r9 7B 9076276,
J12a r_people train 9076278, J12b r6 train 9076279. people_test.json is the v1 rule (highest-scoring person + most-extended
arm, 19 Nov); people_train.json will use v2 (score >= .7, most pointing-like arm). They can differ only in multi-person frames
(person box / hip keypoints). Accepted; noted.

## 2026-12-03 00:15: J9 r11 robustness (bootstrap 95% CIs; other-nearer split by box centre / nearest edge / edge excluding large or overlapping boxes)
- Proximity bias holds in every split: base other-nearer .342 [.23,.44] (n 73) / .359 [.26,.46] (78) / .323 [.22,.43] (65) vs
  target-nearer .81-.82 [.75,.87]. Non-overlapping CIs everywhere.
- ReFT F2: other-nearer .658 [.55,.77] / .654 [.54,.76] / .615 [.49,.72]: above base's CI in all splits; target-nearer .82-.84.
- Steering (alpha 1) other-nearer .40-.46: overlaps base's frame-level CI (n is small); the paired McNemar (12 vs 1) is the right test.
- Person masked: other-nearer .59-.60 [.45,.71], above base in all splits.
=> The headline real-photo numbers (bias; fix transfer) survive the box-noise checks.
- J7 r8_steer_multi (9075905; L16,18,20,22 together; H200, base acc .703 vs .693 on L40S = bf16 kernel drift, 5/283 frames):
  alpha 1: steer fix .155 / flip .096, other-nearer .45; randdir fix .095 / flip .045 (McNemar 11 vs 16, p .44).
  alpha 2: worse than randdir (5 vs 14, p .06); alpha 4: worse (3 vs 19, p 9e-4).
  => Multi-layer steering over-drives the fingertip tokens: it fixes some errors but breaks correct answers, and at alpha >= 2
  it is no better than noise. The single-layer L20 result (J1, alpha 1: 12 vs 1, p .003) remains the causal evidence; J6
  (L20 sweep) pending. Steering is NOT a usable fix; the learned rank-1 edit is.
- J6 r8_steer_l20 (9075904; L20 only; base identical to r8): alpha 2: fix .058 vs randdir .011 (McNemar 4 vs 3, p 1);
  alpha 4: 2 vs 4; alpha 8: 0 vs 5 (p .06). Steering is non-monotonic: it only helps as a small nudge (alpha 1: 12 vs 1,
  p .003), and larger pushes break the representation. Finer sweep 0.25/0.5/1/1.5 at L20 (J13) requested, which also replicates
  alpha 1. Claim to make: a small causal nudge at L20 helps; it is not a fix.
- J9b robust incl. steering (9078554): every steering condition's other-nearer CI overlaps base in all splits; multi-layer
  steering lowers target-nearer accuracy (.82 -> .69-.76), more than randdir. Confirms: steering is not a fix; the only steering
  evidence is the paired alpha-1 L20 result (replication J13 pending).
- J10 r8 Qwen2.5-VL-7B (9076275; ko L9-18; 283 frames): base acc .664 (LD median 2.0, less confident than 8B), language .951.
  Fingertip knockout: 19/187 correct frames flip vs 1/187 for the random disc (McNemar 18 vs 0, p 7.6e-6); relative drop .18 vs .00.
  Proximity: .733 (target nearer) vs .466 (other nearer): present but weaker than 8B (.81 vs .34).
  => The fingertip read-in and the proximity bias replicate in a second model (an older Qwen generation, NOT a different family).
- J11 r9 Qwen2.5-VL-7B (9076276; 277 frames): tip ~ nearer .82-.91 vs mirrored disc .68-.74, a fingertip-specific excess of
  +.15 to +.23 at every layer (8B: +.13 to +.22). TIP direction R2 peaks mid-depth (L16-20 .37) and collapses late (L24 .01,
  L26 -.09); position alone .02; HAND .63-.73. The same pattern as 8B: the direction is present mid-network and lost before the
  readout. Weaker correct/wrong split (matches 7B's weaker proximity effect).
- J8 head scan (9075906; 150 frames; top-50 synthetic heads ablated ONE AT A TIME; rel LD drop on base-correct frames):
  NO single head is gesture-specific. The largest gesture-minus-language gap is .059 (21:11). The biggest gesture effects (18:15 .14,
  17:4 .08, 15:9 .07) hurt language MORE (.17, .11, .12). Flips <= 6%. The top-10 effect is distributed. A mild L19-21 cluster
  leans gesture (21:11, 20:17, 21:18, 19:14, 20:15: +3 to +6 points each). Held-out combined test J14 requested (select on the
  150 scanned frames, test on the other 133).
- J12a people_train (9076278): person found in 2970/2970 train frames (v2 rule); 591 multi-person frames. J12b r6 train
  (9076279) released. Train replication chained after it: J15 r8 train, J16 r8 train + F2 ReFT, J17 r11 robust train.
- J12b r6 train (9076279): 2970 frames, hand in 2520 (.848); MCP->TIP hits the box .568 (test .629), within 15 deg .374, median
  24.1 deg. Misses are mostly the hanging hand (filtered by select_hands). Sheet: results_scaled/yourefit/fingertips_train_examples.jpg.
  J15/J16 released; J13 steering repeat running since 02:10.
- J13 fine steering sweep at L20 (9078555, L40S): alpha .25: fix .138, 10 vs 0 (p .002); alpha .5: acc .693 -> .742,
  fix .161, ZERO flips, other-nearer .34 -> .44, 14 vs 0 (p 1.2e-4); alpha 1: identical to J1 (deterministic; same frames, so NOT
  an independent replication); alpha 1.5: 9 vs 4 (p .27). A clear dose-response: small nudges help, larger break. Alpha was chosen
  on the test frames, so the independent confirmation is J18 (the train split, alphas .25/.5/1).
- J14 r8_gl8 (9078874): 8 gesture-leaning heads chosen on the 150 scan frames (21:11 20:17 21:18 19:14 20:15 24:29 21:10 24:31),
  tested HELD-OUT on the other 133 frames: gesture rel drop .461 (flip .109) vs matched .078 (.011) and any .013 (0); language
  rel drop .139 (0 flips) vs matched .202. (g - l) on frames correct for both prompts (n 92): top .328 vs matched -.114, Wilcoxon
  p 8e-17; flips 9 vs 0 (McNemar p .004). In-sample .355, so no selection inflation.
  => A pointing-SELECTIVE head GROUP exists in L19-24: no single head is selective, but jointly they hurt pointing about 3x more
  than language (the opposite of matched heads). Revises claim 10: the top-10 synthetic heads are general, but a selective set of
  mid-layer heads (overlapping the synthetic movers 21:11, 21:18) carries pointing.
- !! LEAKAGE CHECK (SCC): F2's photo hands (--hand_dir data/hands_yrf_preview, 8 hands) are crops of YouRefIt TEST frames
  (8 people, cs_p_241/269/276/277/281/284/312/324). r8 test: 4 frames ARE hand-source frames; 28/283 share a person with an F2
  hand. Train: 0 shared frames or people (person prefixes never cross splits). So F2 is NOT purely synthetic-trained w.r.t. the
  test split; my earlier statement ("hands from separate plain-background photos") was wrong.
  Test sensitivity (paired McNemar): excluding the 8 people, other-nearer .367 -> .633 (n 60; 19 fixed / 3 broken; p .0009);
  overall .729 -> .784 (36/22, p .087). Only those people: other-nearer .231 -> .769 (n 13).
  => Report the test-split fix EXCLUDING those 8 people (or flag the overlap). The TRAIN split is the clean independent test
  (J15 base vs J16 F2: other-nearer .733 with F2; base pending).

## 2026-12-03 ~03:00: TRAIN-SPLIT REPLICATION (clean: no frame or person overlap with the F2 hand crops); n 590, base acc .708
- Fingertip knockout: flip .108 vs random disc .014 (42 vs 3, McNemar p 9e-10); rel drop .179 vs .000 (p 4e-25). [test .112 / .005]
- Top-10 heads: flip .139, rel drop .420 vs matched -.075 (p 1e-45); language rel drop .348: again general. [test same pattern]
- Attention: 18:15 tip .103 vs random .0095 (tip > random in 99.8%), p 3e-98; 22:11, 23:30 likewise.
- Proximity: target-nearer .785 (n 433) vs other-nearer .497 (n 157). Same direction, smaller gap than test (.81 vs .34).
- F2 ReFT (independent): all .708 -> .780 (99 fixed / 57 broken, p .001); OTHER-NEARER .497 -> .732 (48/11, p 1.2e-6);
  target-nearer .785 -> .797 (p .68). Gain +23.5 points where the error occurs (test excluding overlapping people: +27).
=> All test-split real-photo findings replicate on 590 independent frames.
- J17 robust train (9078934): base other-nearer .497 [.42,.58] / .466 [.39,.54] / .437 [.35,.52] vs target-nearer .79-.80
  [.75,.83]; F2 other-nearer .732 [.66,.80] / .696 [.62,.76] / .698 [.62,.78]; F2 target-nearer +1 (CIs overlap). Non-overlapping
  CIs in all three splits. HEADLINE (clean): fix .50 -> .73 on 157 other-nearer train frames (590 total), 95% CI .66-.80.
- J18 train steering (9079017; L20; n 590): alpha .25: 20 vs 1 (p 2e-5); alpha .5: acc .709 -> .759, fixes 18.0% of wrong, breaks
  0.2%, 30 vs 0 vs randdir (p 1.9e-9); alpha 1: 23 vs 2. The alpha picked on test (.5) generalises to held-out train.
  Other-nearer .497 -> .554 (+5.7; F2 +23.5): steering is causal evidence, F2 is the fix.
ALL REAL-PHOTO JOBS DONE (J1-J18). Final status in research_notes/real_photo_evidence_2026-12-02.md.
