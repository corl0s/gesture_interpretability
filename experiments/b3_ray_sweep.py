"""B3 ray sweep: does a drawn ray help because the model traces the line, or because the line touches the target?

b3_prompts: a dashed ray from the fingertip to the canvas edge lifts accuracy from ~.5 to ~.93. The ray runs
through the target, so the model may only pick the object the line touches (proximity again). Here the ray
is drawn from the fingertip toward the target and stopped at a fraction of the way to the target's edge
(R = OBJ_PX/2 from its centre), far setting, both name orders:
  none           no ray (baseline)
  f25, f50, f75  the ray stops at 25 / 50 / 75 % of the gap between the fingertip and the target's edge
  edge           the ray stops at the target's edge (just touches it)
  full           the ray runs to the canvas edge (as b3_prompts)
  wrong          a full ray from the fingertip toward the FOIL (the hand points at the target)
If the model traces direction, the short rays already help; if it reads contact / the nearest object to the
line's end, accuracy tracks whether the line's end is nearer the target than the foil ("end_nearest" in the
rows) and 'wrong' sends it to the foil. Output: <out>/<model>/gesture_raysweep/<cue>.json.
"""
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from PIL import ImageDraw
from tqdm import tqdm

from deixis import gesture as G
from deixis.common import base_parser, load_vlm, out_dir, save_json

RAY_COLOR = (255, 230, 0)
CONDS = ("none", "f25", "f50", "f75", "edge", "full", "wrong")


def dashed(img, p0, u, length, dash=14, gap=10, width=4):
    d = ImageDraw.Draw(img)
    s = 0.0
    while s < length:
        a = (p0[0] + u[0] * s, p0[1] + u[1] * s)
        e = min(length, s + dash)
        b = (p0[0] + u[0] * e, p0[1] + u[1] * e)
        d.line([a, b], fill=RAY_COLOR, width=width)
        s += dash + gap
    return img


def summ(rows, c):
    a = np.array([r[f"{c}_tf"] for r in rows])
    b = np.array([r[f"{c}_ts"] for r in rows])
    return {"n": len(rows), "acc_order_balanced": round(float(((a > 0).mean() + (b > 0).mean()) / 2), 4),
            "acc_avg_orders": round(float(((a + b) / 2 > 0).mean()), 4),
            "median_ld_avg": round(float(np.median((a + b) / 2)), 4)}


def main():
    p = base_parser(__doc__)
    p.add_argument("--kang_obj_dir", required=True)
    p.add_argument("--hand_dir", required=True)
    p.add_argument("--exclude_hands", default="")
    p.add_argument("--cue", default="photo", choices=["photo", "cartoon", "arrow"])
    p.add_argument("--scene_start", type=int, default=100)
    p.add_argument("--scene_end", type=int, default=160)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--n_examples", type=int, default=1)
    p.add_argument("--save_every", type=int, default=10)
    args = p.parse_args()

    vlm = load_vlm(args)
    vlm.answer_aliases = {}
    od = out_dir(args, "gesture_raysweep")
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
    R = G.OBJ_PX / 2
    rows = []
    for n_sc, si in enumerate(tqdm(range(args.scene_start, args.scene_end), desc=f"raysweep {args.cue}")):
        sc = G.make_scene(si, names, hands, args.kang_obj_dir, args.hand_dir, k=args.k, seed=args.seed)
        rng = random.Random(f"{args.seed}-q-{si}")
        for origin, targets in sc.valid.items():
            for t in targets:
                f = G.foil_index(sc, t, origin, rng, ok_pair)
                rng.random()
                T, F = sc.objects[t][0], sc.objects[f][0]
                tc, fc = G.cell_center(sc.objects[t][1]), G.cell_center(sc.objects[f][1])
                geo = G.geometry(sc, origin, t)
                tip = geo["tip"]
                u = ((tc[0] - tip[0]) / math.dist(tip, tc), (tc[1] - tip[1]) / math.dist(tip, tc))
                uf = ((fc[0] - tip[0]) / math.dist(tip, fc), (fc[1] - tip[1]) / math.dist(tip, fc))
                gap = max(0.0, math.dist(tip, tc) - R)
                base = G.render(sc, origin, t, args.cue, args.kang_obj_dir, args.hand_dir)
                lengths = {"f25": .25 * gap, "f50": .5 * gap, "f75": .75 * gap, "edge": gap, "full": 1.5 * G.CANVAS}
                imgs = {"none": base}
                r = {"scene": si, "origin": origin, "target": T, "foil": F, "hand": sc.hand,
                     "tip_nearest_is_target": geo["tip_nearest"] == t}
                for c, L in lengths.items():
                    imgs[c] = dashed(base.copy(), tip, u, L)
                    end = (tip[0] + u[0] * min(L, 2000), tip[1] + u[1] * min(L, 2000))
                    d = [math.dist(end, G.cell_center(cc)) for _, cc in sc.objects]
                    r[f"end_nearest_{c}"] = int(np.argmin(d)) == t
                imgs["wrong"] = dashed(base.copy(), tip, uf, 1.5 * G.CANVAS)
                if n_sc < args.n_examples:
                    for c in CONDS:
                        imgs[c].save(os.path.join(ex_dir, f"s{si}_{origin}_t{t}_{c}.jpg"), quality=85)
                for c in CONDS:
                    for key, (a, b) in (("tf", (T, F)), ("ts", (F, T))):
                        enc = vlm.encode(imgs[c], G.QUERY.format(cue=cw, first=a, second=b), prefix=G.PREFIX.format(cue=cw))
                        lp = torch.log_softmax(vlm.forward(enc).float(), -1)
                        r[f"{c}_{key}"] = round(float(lp[first_tok[T]] - lp[first_tok[F]]), 4)
                rows.append(r)
        if args.save_every and (n_sc + 1) % args.save_every == 0:
            save_json({"rows": rows}, path)
    s = {c: summ(rows, c) for c in CONDS}
    for c in ("f25", "f50", "f75"):  # split by whether the ray's end is nearest the target
        yes = [r for r in rows if r[f"end_nearest_{c}"]]
        no = [r for r in rows if not r[f"end_nearest_{c}"]]
        if yes:
            s[f"{c}_end_nearest_target"] = summ(yes, c)
        if no:
            s[f"{c}_end_nearest_other"] = summ(no, c)
    save_json({"rows": rows, "summary": s, "cue": args.cue, "model": vlm.model_id}, path)
    print(f"{args.cue}: n={len(rows)}")
    for k, v in s.items():
        print(f"  {k:26s} {v}")


if __name__ == "__main__":
    main()
