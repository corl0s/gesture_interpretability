# Shooting protocol: real minimal pairs for pointing (fingertip far vs fingertip near a distractor)

Goal: real photos where ONLY the hand's reach changes. The pointing direction and everything else stay fixed.
These are the real-world version of the synthetic "far" vs "foil-side" pairs, and they are used for the same
analyses (behaviour, region/head patching, knockout, tip probe, the rank-1 fix).

## Equipment
- Phone or camera on a tripod (the camera must NOT move within a scene). Fixed exposure and focus if the phone allows.
- A table or floor area with 4–6 everyday objects, 20–40 cm apart.
- Masking tape to mark the pointer's two standing (or arm) positions.
- 1–3 volunteers (more people = more hand variety). Get their consent to use the photos in research and a paper.

## One scene = one fixed camera + one object layout
For each scene, choose a TARGET and a DISTRACTOR so that:
- the distractor is NOT on the line from the hand to the target (at least ~45° off that line);
- when the person reaches in, their fingertip can stop next to the distractor (5–15 cm away) while still aimed at
  the target.

Take these shots, without moving the camera or the objects:
1. `far`: the person points at the target from a distance; the fingertip is far from every object (> 40 cm).
2. `near`: the same pointing direction (aim at the target), but the person leans or steps in so the fingertip
   stops next to the distractor. Keep the arm and finger in a straight line toward the target.
3. `near_target` (control): the fingertip stops next to the target itself (checks that "near" alone is not penalised).
4. `empty` (control): the same scene with no person (for "remove the hand" tests).
Repeat 1–2 with the left hand if possible.

Then swap the roles: pick a new target and distractor in the same layout, and repeat. About 3–4 target/distractor
combinations per layout.

## How many
- 8–10 layouts × 3–4 combinations × 2 shots ≈ 60–80 pairs per session (about 2 hours).
- Aim for 150–200 pairs over 2–3 sessions, with at least 2 rooms and 2 people.

## Variety (important, so that the fix can't learn a layout shortcut)
- Vary the camera height and angle (eye level, from above at 45°, from the side).
- Vary the room, background and lighting.
- Vary object types and sizes; avoid using the same object as the distractor every time.
- Vary which side the hand enters from.

## Naming and notes
`<session>_<layout>_<combo>_<shot>.jpg`, e.g. `s1_L03_c2_near.jpg`.
Keep one CSV row per combination: `session, layout, combo, target_name, distractor_name, hand (L/R), notes`.
Use short, distinct object names that a model would use ("mug", "stapler", "banana"), and never two objects with
the same name in one layout.

## Quality checks before leaving the room
- The camera did not move: overlay `far` and `near` and check that only the person changed.
- The fingertip is visible (not hidden behind the hand) in both shots.
- In `near`, the finger still visibly points at the target, not at the distractor.
