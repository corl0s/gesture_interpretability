"""B3 reach control: can the model use pointing at all, or does it only fail to extend the ray?

The same scenes, targets, foils and name order as b1/b3, with the cue in three positions along the same ray
(deixis/gesture.py, cue_base): far (base on the canvas edge, fingertip >= MIN_GAP short of the target, the
B1 setting), near (the same cue slid along the ray so the fingertip ends REACH_TIP["near"] px from the
target centre) and touch (fingertip on the object). far/near/touch are compared on the pairs that are clear
of other objects in all three, image for image. The hand's size, direction and appearance do not change;
only where it sits on the ray.
Proximity control, foil_side: the fingertip sits next to the FOIL (deixis/gesture.py, foil_side_pose) but
the cue points at the TARGET. A model that follows the direction picks the target; one that picks whatever
the finger is near picks the foil (accuracy < .5). Scored on the pairs where such a pose exists, against far
on the same pairs.
Behaviour only (forced prefix, LD = lp(target) - lp(foil)); one row per (pair, cue) with ld_<condition>
(None where the condition does not exist). Output: <out>/<model>/gesture_reach/reach_<cues>.json; example images
in examples/.
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from tqdm import tqdm

from deixis import gesture as G
from deixis.common import base_parser, load_vlm, out_dir, save_json

REACHES = ("far", "near", "touch")
CONDS = REACHES + ("foil_side",)


def summary(rows, key):
    if not rows:
        return {"n": 0}
    ld = np.array([r[key] for r in rows])
    tf = np.array([r["target_first"] for r in rows])
    c = ld > 0
    hard = np.array([not r["far_tip_nearest_is_target"] for r in rows])
    return {"n": len(rows), "acc": round(float(c.mean()), 4),
            "acc_order_balanced": round(float((c[tf].mean() + c[~tf].mean()) / 2), 4) if tf.any() and (~tf).any() else None,
            "acc_far_tip_nearest_not_target": round(float(c[hard].mean()), 4) if hard.any() else None,
            "pick_first_named": round(float((c == tf).mean()), 4), "median_ld": round(float(np.median(ld)), 4)}


def main():
    p = base_parser(__doc__)
    p.add_argument("--kang_obj_dir", required=True)
    p.add_argument("--hand_dir", required=True)
    p.add_argument("--exclude_hands", default="")
    p.add_argument("--cues", default="photo,cartoon,arrow")
    p.add_argument("--scene_start", type=int, default=100)
    p.add_argument("--scene_end", type=int, default=200)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--n_examples", type=int, default=3, help="scenes whose images are saved")
    p.add_argument("--save_every", type=int, default=10)
    args = p.parse_args()

    vlm = load_vlm(args)
    vlm.answer_aliases = {}
    od = out_dir(args, "gesture_reach")
    ex_dir = os.path.join(od, "examples")
    os.makedirs(ex_dir, exist_ok=True)
    path = os.path.join(od, f"reach_{args.cues.replace(',', '-')}.json")
    with open(os.path.join(args.hand_dir, "hands.json")) as f:
        hands = [h for h in sorted(json.load(f)) if h not in set(args.exclude_hands.split(","))]
    names = G.pool(args.kang_obj_dir)
    first_tok = {n: vlm.tok.encode(" " + n, add_special_tokens=False)[0] for n in names}
    last_sub = {n: vlm.tok.tokenize(" " + n)[-1] for n in names}

    def ok_pair(a, b):
        return first_tok[a] != first_tok[b] and last_sub[a] != last_sub[b]

    cues = [c for c in args.cues.split(",") if c]
    rows = []
    for n_sc, si in enumerate(tqdm(range(args.scene_start, args.scene_end), desc="reach")):
        far = G.make_scene(si, names, hands, args.kang_obj_dir, args.hand_dir, k=args.k, seed=args.seed)
        sc = G.make_scene(si, names, hands, args.kang_obj_dir, args.hand_dir, k=args.k, seed=args.seed,
                          reaches=REACHES)
        rng = random.Random(f"{args.seed}-q-{si}")  # same draws as b1/b3 (iterate the far valid set)
        for origin, targets in far.valid.items():
            for t in targets:
                f = G.foil_index(far, t, origin, rng, ok_pair)
                swap = rng.random() < 0.5
                T, F = far.objects[t][0], far.objects[f][0]
                first, second = (F, T) if swap else (T, F)
                far_geo = G.geometry(far, origin, t)
                in_all = t in sc.valid.get(origin, [])
                side = G.foil_side_pose(far, t, f, args.kang_obj_dir, args.hand_dir)
                if not in_all and side is None:
                    continue
                for cue in cues:
                    cw = G.CUE_WORD[cue]
                    r = {"scene": si, "origin": origin, "cue": cue, "target": T, "foil": F,
                         "target_first": not swap, "hand": far.hand, "in_all_reaches": in_all,
                         "has_foil_side": side is not None, "far_tip_gap": round(far_geo["tip_gap"], 1),
                         "far_tip_nearest_is_target": far_geo["tip_nearest"] == t}
                    for cond in CONDS:
                        if (cond in ("near", "touch") and not in_all) or (cond == "foil_side" and side is None):
                            r[f"ld_{cond}"] = None
                            continue
                        img = G.render(far, origin, t, cue, args.kang_obj_dir, args.hand_dir,
                                       reach=cond if cond in REACHES else None,
                                       pose=side if cond == "foil_side" else None)
                        if n_sc < args.n_examples:
                            img.save(os.path.join(ex_dir, f"s{si}_{origin}_t{t}_{cue}_{cond}.jpg"), quality=85)
                        enc = vlm.encode(img, G.QUERY.format(cue=cw, first=first, second=second),
                                         prefix=G.PREFIX.format(cue=cw))
                        lp = torch.log_softmax(vlm.forward(enc).float(), -1)
                        r[f"ld_{cond}"] = round(float(lp[first_tok[T]] - lp[first_tok[F]]), 4)
                    rows.append(r)
        if args.save_every and (n_sc + 1) % args.save_every == 0:
            save_json({"rows": rows}, path)
    summ = {}
    for c in cues:
        rc = [x for x in rows if x["cue"] == c]
        A = [x for x in rc if x["in_all_reaches"]]
        S = [x for x in rc if x["has_foil_side"]]
        summ[c] = {**{k: summary(A, f"ld_{k}") for k in REACHES},
                   "far_on_foil_side_set": summary(S, "ld_far"), "foil_side": summary(S, "ld_foil_side")}
    save_json({"rows": rows, "summary": summ, "model": vlm.model_id, "reach_tip": G.REACH_TIP}, path)
    for c in cues:
        for k, v in summ[c].items():
            print(f"  {c:8s} {k:22s} {v}")


if __name__ == "__main__":
    main()
