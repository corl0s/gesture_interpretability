# Point 2 (where the pointing decision lives): literature check, 2026-11-30

Searched with web search plus arXiv abstracts. I did NOT read full texts unless stated; verify before citing.

## Has anyone done a mechanistic study of pointing/gesture in VLMs?
No paper found that patches, probes or edits VLM internals for pointing or deictic gestures. Gesture work is all
behavioural or architectural:
- EgoPoint-Bench (2604.21461, ACL 2026): benchmark. Names "Referential Hallucination", i.e. reliance on visual
  proximity/saliency. Observational only; no internals. Our earlier notes: the finger is always aimed at the target, so
  proximity and direction are confounded in their data.
- GesVLA (2605.22812): gesture-aware VLA. The web-search summary says it reports that native MLLMs pick the object
  nearest the fingertip in image space (not verified in the full text). Architectural fix, no mechanism.
- VistaRef (2606.24498): pointing-to-object detector with explicit ray modelling; attention maps near the fingertip.
  A detector, not a VLM mechanism.
- GIVE (2606.13435), DeicticVLA (2608.28108), EgoPointVQA (2603.12533): data, overlays or architecture; no internals.

## Closest mechanistic work (must cite and position against)
- Kang et al. 2601.12626: spatial IDs on object words (our template).
- "Knowing Isn't Always Saying: When Do Spatial Encodings Reach Answers in VLMs?" (2608.22916): direction patching of
  Kang-style spatial IDs across layers, positions and prompts in 10 VLMs; influence on answers only at mid-to-deep
  depth; transport can re-emerge at the final prefix token. Same "encoded but not used" framing, for object spatial
  IDs, not gestures. CLOSEST METHOD COMPETITOR.
- "Pathways of Visual Information Flow in VLMs" (2607.03358): a direct pathway (last token reads image tokens) vs a
  text-mediated one (image -> query tokens -> last token); task-dependent; ablation reveals fallbacks. Our result
  (fingertip tokens -> answer prefix "at" -> last token) is the text-mediated pathway; we should use their framing.
- "Gaze Heads: How VLMs Look at What They Describe" (2606.14703, gaze.baulab.info): in Qwen3-VL-8B (our model), a
  small set of heads in L20-28 (densest L21-25) track the described region; steering flips outputs only in that band.
  This overlaps our L18-24 hand-off. Directly relevant to the head-patching experiment.
- "Signals Are Present, Predictions Fail" (2603.02865): edge direction in diagrams is linearly decodable but not used
  in answers; causal interventions. The same "see but don't use" claim, for arrows in diagrams.
- "Vision-Default, Prior-Override" (2606.28273): early routing heads plus late writing heads for perception-knowledge
  conflict.
- Relational-reasoning probing (2608.23518): arrow direction near chance across layers (summary only).

## Novelty after the check
- New: the mechanism of GESTURE resolution. Proximity readout localised at fingertip tokens -> answer prefix; no object
  ID; a proximity name tag; a rank-1 input-conditioned repair; image route cue-specific vs text route cue-general.
- Not new on its own: "encoded but not used" (2608.22916, 2603.02865); text-mediated routing (2607.03358);
  proximity errors in pointing (EgoPoint-Bench, GesVLA).
- Risk: the project repo github.com/corl0s/gesture_interpretability is PUBLIC and indexed by web search (it came up
  in these results).
