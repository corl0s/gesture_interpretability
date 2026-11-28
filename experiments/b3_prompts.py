"""B3 prompt and visual aids: which inference-time help lets the model follow the pointing ray?

On the B1 scenes (far setting: the fingertip stops short), behaviour only, each image scored with the two
names in both orders (so the first-named bias can be measured and cancelled):
  base     the B1 question
  instr    an instruction to extend the pointing line beyond the tip, then the same question
  ray      the image with a thin dashed line drawn from the fingertip along the pointing direction to the
           canvas edge (a hand-pose estimator could draw it; here it comes from the render geometry)
  ray_only the dashed line alone, the cue removed (does the model use the line, or the line plus the hand?)
For each condition: accuracy with the target named first / second, the order-balanced accuracy, and "avg",
the accuracy of the LD averaged over the two orders (a free debiasing fix). Output:
<out>/<model>/gesture_prompts/<cue>.json.
"""
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from PIL import Image, ImageDraw
from tqdm import tqdm

from deixis import gesture as G
from deixis.common import base_parser, load_vlm, out_dir, save_json

INSTR = ("Imagine a straight line that starts at the tip of the {cue} and continues in the direction the "
         "{cue} points, past its tip. ")
RAY_COLOR = (255, 230, 0)


def draw_ray(img, tip, u, dash=14, gap=10, width=4):
    d = ImageDraw.Draw(img)
    s, n = 0.0, G.CANVAS * 1.5
    while s < n:
        a = (tip[0] + u[0] * s, tip[1] + u[1] * s)
        b = (tip[0] + u[0] * min(n, s + dash), tip[1] + u[1] * min(n, s + dash))
        if not (-50 <= a[0] <= G.CANVAS + 50 and -50 <= a[1] <= G.CANVAS + 50):
            break
        d.line([a, b], fill=RAY_COLOR, width=width)
        s += dash + gap
    return img


def summ(rows, key):
    a = np.array([r[f"{key}_tf"] for r in rows])  # LD with target named first
    b = np.array([r[f"{key}_ts"] for r in rows])  # LD with target named second
    return {"acc_target_first": round(float((a > 0).mean()), 4), "acc_target_second": round(float((b > 0).mean()), 4),
            "acc_order_balanced": round(float(((a > 0).mean() + (b > 0).mean()) / 2), 4),
            "acc_avg_orders": round(float(((a + b) / 2 > 0).mean()), 4),
            "median_ld_avg": round(float(np.median((a + b) / 2)), 4), "n": len(rows)}


def main():
    p = base_parser(__doc__)
    p.add_argument("--kang_obj_dir", required=True)
    p.add_argument("--hand_dir", required=True)
    p.add_argument("--exclude_hands", default="")
    p.add_argument("--cue", default="photo", choices=["photo", "cartoon", "arrow"])
    p.add_argument("--scene_start", type=int, default=100)
    p.add_argument("--scene_end", type=int, default=160)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--n_examples", type=int, default=2)
    p.add_argument("--save_every", type=int, default=10)
    args = p.parse_args()

    vlm = load_vlm(args)
    vlm.answer_aliases = {}
    od = out_dir(args, "gesture_prompts")
    ex_dir = os.path.join(od, "examples")
    os.makedirs(ex_dir, exist_ok=True)
    path = os.path.join(od, f"{args.cue}.json")
    with open(os.path.join(args.hand_dir, "hands.json")) as f:
        hands = [h for h in sorted(json.load(f)) if h not in set(args.exclude_hands.split(","))]
    names = G.pool(args.kang_obj_dir)
    first_tok = {n: vlm.tok.encode(" " + n, add_special_tokens=False)[0] for n in names}
    last_sub = {n: vlm.tok.tokenize(" " + n)[-1] for n in names}

    def ok_pair(a, b):
        return first_tok[a] != first_tok[b] and last_sub[a] != last_sub[b]

    cw = G.CUE_WORD[args.cue]
    conds = ("base", "instr", "ray", "ray_only")
    rows = []
    for n_sc, si in enumerate(tqdm(range(args.scene_start, args.scene_end), desc=f"prompts {args.cue}")):
        sc = G.make_scene(si, names, hands, args.kang_obj_dir, args.hand_dir, k=args.k, seed=args.seed)
        rng = random.Random(f"{args.seed}-q-{si}")
        for origin, targets in sc.valid.items():
            for t in targets:
                f = G.foil_index(sc, t, origin, rng, ok_pair)
                rng.random()  # keep the b1 draw sequence (order is not used: both orders are scored)
                T, F = sc.objects[t][0], sc.objects[f][0]
                geo = G.geometry(sc, origin, t)
                tc = G.cell_center(sc.objects[t][1])
                o = G.ORIGINS[origin]
                du = math.dist(o, tc)
                u = ((tc[0] - o[0]) / du, (tc[1] - o[1]) / du)
                img = G.render(sc, origin, t, args.cue, args.kang_obj_dir, args.hand_dir)
                imgs = {"base": img, "instr": img, "ray": draw_ray(img.copy(), geo["tip"], u)}
                # ray_only: the cue erased to the black background (it touches no object, so nothing else changes)
                arr = np.array(img)
                arr[G.cue_mask(args.cue, o, tc, sc.hand, args.hand_dir)] = 0
                imgs["ray_only"] = draw_ray(Image.fromarray(arr), geo["tip"], u)
                if n_sc < args.n_examples:
                    for c in ("ray", "ray_only"):
                        imgs[c].save(os.path.join(ex_dir, f"s{si}_{origin}_t{t}_{c}.jpg"), quality=85)
                r = {"scene": si, "origin": origin, "target": T, "foil": F, "hand": sc.hand,
                     "tip_nearest_is_target": geo["tip_nearest"] == t}
                for c in conds:
                    pre = INSTR.format(cue=cw) if c == "instr" else ""
                    for key, (a, b) in (("tf", (T, F)), ("ts", (F, T))):
                        q = pre + G.QUERY.format(cue=cw, first=a, second=b)
                        enc = vlm.encode(imgs[c], q, prefix=G.PREFIX.format(cue=cw))
                        lp = torch.log_softmax(vlm.forward(enc).float(), -1)
                        r[f"{c}_{key}"] = round(float(lp[first_tok[T]] - lp[first_tok[F]]), 4)
                rows.append(r)
        if args.save_every and (n_sc + 1) % args.save_every == 0:
            save_json({"rows": rows}, path)
    s = {c: summ(rows, c) for c in conds}
    hard = [r for r in rows if not r["tip_nearest_is_target"]]
    s.update({f"{c}_tip_nearest_not_target": summ(hard, c) for c in conds} if hard else {})
    save_json({"rows": rows, "summary": s, "cue": args.cue, "model": vlm.model_id, "instr": INSTR}, path)
    print(f"{args.cue}: n={len(rows)}")
    for k, v in s.items():
        print(f"  {k:30s} {v}")


if __name__ == "__main__":
    main()
