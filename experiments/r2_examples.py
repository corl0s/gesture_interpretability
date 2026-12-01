"""R2 examples: render YouRefIt frames for each wrist-nearest x arm-angle cell of the R1 analysis.

For each of the four cells (nearest-to-wrist = target/other x arm angle = target/other) pick k frames
(half answered correctly, half wrongly, when available) and draw: target box (green), other object's box
(red), wrist (dot) and the elbow->wrist ray extended across the image (yellow), with the model's LD.
Reads images read-only from the YouRefIt zip; writes only the rendered PNGs and an index JSON.
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PIL import ImageDraw

from deixis.yourefit import DEFAULT_ZIP, YouRefIt, center
from r2_proximity import angle, box_dist

CELLS = [("dT_aT", True, True, "hand nearest TARGET, arm at TARGET"),
         ("dT_aO", True, False, "hand nearest TARGET, arm at OTHER"),
         ("dO_aT", False, True, "hand nearest OTHER, arm at TARGET"),
         ("dO_aO", False, False, "hand nearest OTHER, arm at OTHER")]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--r1", required=True, help="R1 *_rows.json")
    p.add_argument("--people", required=True)
    p.add_argument("--zip", default=DEFAULT_ZIP)
    p.add_argument("--out", required=True, help="output directory for PNGs")
    p.add_argument("--k", type=int, default=4, help="frames per cell")
    p.add_argument("--max_side", type=int, default=768)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rows = json.load(open(args.r1))
    people = json.load(open(args.people))
    yr, refs = YouRefIt(args.zip), {}

    def getref(i):
        if i not in refs:
            refs[i] = yr.ref(i)
        return refs[i]

    frames = []
    for row in rows:
        for own, other, ld, tgt, oth in ((row["id_x"], row["id_y"], row["ld_x"], row["target_x"], row["target_y"]),
                                         (row["id_y"], row["id_x"], row["ld_y"], row["target_y"], row["target_x"])):
            person = people.get(own)
            if not person or not person.get("ray"):
                continue
            ray, wrist = person["ray"], person["ray"][1]
            t_box, o_box = getref(own).bbox, getref(other).bbox
            ta, oa = angle(ray, center(t_box)), angle(ray, center(o_box))
            if ta is None or oa is None:
                continue
            frames.append({"id": own, "other_id": other, "scene": row["scene"], "pair": row["pair"],
                           "target": tgt, "other": oth, "question": row.get("question", ""), "ld": ld,
                           "correct": ld > 0, "d_target": box_dist(wrist, t_box) < box_dist(wrist, o_box),
                           "a_target": ta < oa, "angle_target_deg": ta, "angle_other_deg": oa,
                           "wrist_to_target": box_dist(wrist, t_box), "wrist_to_other": box_dist(wrist, o_box),
                           "ray": ray, "t_box": t_box, "o_box": o_box})
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)
    index = []
    for name, d, a, title in CELLS:
        cell = [f for f in frames if f["d_target"] == d and f["a_target"] == a]
        right = [f for f in cell if f["correct"]]
        wrong = [f for f in cell if not f["correct"]]
        rng.shuffle(right); rng.shuffle(wrong)
        pick = right[: (args.k + 1) // 2] + wrong[: args.k // 2]
        pick += [f for f in right + wrong if f not in pick][: args.k - len(pick)]
        for j, f in enumerate(pick):
            img, s = yr.image(getref(f["id"]), args.max_side)
            img = img.convert("RGB")
            dr = ImageDraw.Draw(img)
            sc = lambda b: [v * s for v in b]
            dr.rectangle(sc(f["t_box"]), outline=(0, 200, 0), width=4)
            dr.rectangle(sc(f["o_box"]), outline=(230, 40, 40), width=4)
            (ex, ey), (wx, wy) = f["ray"]
            ux, uy = wx - ex, wy - ey
            far = 4000 / max(1e-6, (ux * ux + uy * uy) ** .5)
            dr.line([ex * s, ey * s, (wx + ux * far) * s, (wy + uy * far) * s], fill=(255, 210, 0), width=3)
            dr.ellipse([wx * s - 7, wy * s - 7, wx * s + 7, wy * s + 7], fill=(255, 210, 0), outline=(0, 0, 0))
            verdict = "RIGHT" if f["correct"] else "WRONG"
            txt = (f"{title} | target (green): {f['target']} | other (red): {f['other']} | "
                   f"model {verdict} (LD {f['ld']:+.2f})")
            dr.rectangle([0, 0, img.width, 22], fill=(0, 0, 0))
            dr.text((6, 5), txt, fill=(255, 255, 255))
            fn = f"{name}_{j}_{verdict.lower()}_{f['id']}.png"
            img.save(os.path.join(args.out, fn))
            index.append({k: v for k, v in f.items() if k not in ("ray", "t_box", "o_box")} | {"cell": name, "file": fn})
        print(f"{name}: n={len(cell)} right={len(right)} wrong={len(wrong)} -> {len(pick)} rendered")
    json.dump(index, open(os.path.join(args.out, "index.json"), "w"), indent=1)
    print(f"wrote {len(index)} PNGs to {args.out}")


if __name__ == "__main__":
    main()
