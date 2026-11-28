"""B3 tag probe: is the "pointed at" name tag a "near the fingertip" tag?

The behaviour follows the object nearest the fingertip (b3_reach: foil_side collapses). Here the name tag
(b2_analyse's direction w, fitted on far images of scenes 0-99) is read on the same four placements as
b3_reach: far, near, touch (fingertip on the ray, short of / near / on the target) and foil_side (fingertip
next to the foil, pointing at the target). Each image is run with the names in both orders and the read-out
is summed over the two, which cancels the word-position offset on the projection:
    tag = [w.(x_T - x_F)]_(T first) + [w.(x_T - x_F)]_(T second)     > 0 = the tag favours the target
tag accuracy below .5 on foil_side means the tag marks the object near the fingertip, not the pointed one.
With --rays, three more placements on the far image: a dashed ray from the fingertip to the canvas edge
(ray_full; runs through the target), stopped halfway to the target (ray_half), or full toward the foil
(ray_wrong): does the tag move to whatever object the drawn line touches?
With --lora <lora.pt> (from b4_finetune) the fine-tuned model is probed with the BASE model's tag direction:
does fine-tuning make the same tag mark the pointed object?
The behaviour (LD summed over both orders) is reported alongside. Output:
<out>/<model>/gesture_tagprobe/<cue>.json.
"""
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from tqdm import tqdm

from deixis import gesture as G
from deixis.common import base_parser, load_vlm, out_dir, save_json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b3_ray_sweep import dashed  # noqa: E402
from b4_finetune import add_lora  # noqa: E402

CONDS = ("far", "near", "touch", "foil_side")
RAY_CONDS = ("ray_full", "ray_half", "ray_wrong")


def main():
    p = base_parser(__doc__)
    p.add_argument("--kang_obj_dir", required=True)
    p.add_argument("--hand_dir", required=True)
    p.add_argument("--exclude_hands", default="")
    p.add_argument("--cue", default="photo", choices=["photo", "cartoon", "arrow"])
    p.add_argument("--scene_start", type=int, default=100)
    p.add_argument("--scene_end", type=int, default=160)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--steer_dirs", required=True)
    p.add_argument("--layers", default="20,22,24")
    p.add_argument("--save_every", type=int, default=10)
    p.add_argument("--rays", action="store_true", help="also the drawn-ray placements")
    p.add_argument("--lora", default="", help="lora.pt from b4_finetune: probe the fine-tuned model")
    p.add_argument("--out_tag", default="", help="suffix for the output file name (e.g. _dir)")
    args = p.parse_args()
    conds = CONDS + (RAY_CONDS if args.rays else ())

    vlm = load_vlm(args)
    vlm.answer_aliases = {}
    od = out_dir(args, "gesture_tagprobe")
    path = os.path.join(od, f"{args.cue}{'_rays' if args.rays else ''}{'_ft' if args.lora else ''}{args.out_tag}.json")
    if args.lora:
        ls = torch.load(args.lora, weights_only=False)
        mods = add_lora(vlm.model.model.language_model, ls["rank"], ls["alpha"], layers=ls.get("layers"))
        assert len(mods) == len(ls["A"]), (len(mods), len(ls["A"]))
        for m, A, B in zip(mods, ls["A"], ls["B"]):
            m.A.data.copy_(A.to(m.A.device))
            m.B.data.copy_(B.to(m.B.device))
        print(f"loaded LoRA {args.lora}: {len(mods)} modules")
    with open(os.path.join(args.hand_dir, "hands.json")) as f:
        hands = [h for h in sorted(json.load(f)) if h not in set(args.exclude_hands.split(","))]
    names = G.pool(args.kang_obj_dir)
    first_tok = {n: vlm.tok.encode(" " + n, add_special_tokens=False)[0] for n in names}
    last_sub = {n: vlm.tok.tokenize(" " + n)[-1] for n in names}

    def ok_pair(a, b):
        return first_tok[a] != first_tok[b] and last_sub[a] != last_sub[b]

    sd = torch.load(args.steer_dirs, weights_only=False)
    layers = [int(x) for x in args.layers.split(",") if x]
    W = {L: sd["dirs"][args.cue][sd["layers"].index(L)].float() for L in layers}
    cw = G.CUE_WORD[args.cue]
    rows = []
    for n_sc, si in enumerate(tqdm(range(args.scene_start, args.scene_end), desc=f"tagprobe {args.cue}")):
        far = G.make_scene(si, names, hands, args.kang_obj_dir, args.hand_dir, k=args.k, seed=args.seed)
        allr = G.make_scene(si, names, hands, args.kang_obj_dir, args.hand_dir, k=args.k, seed=args.seed,
                            reaches=("far", "near", "touch"))
        rng = random.Random(f"{args.seed}-q-{si}")
        for origin, targets in far.valid.items():
            for t in targets:
                f = G.foil_index(far, t, origin, rng, ok_pair)
                rng.random()
                T, F = far.objects[t][0], far.objects[f][0]
                in_all = t in allr.valid.get(origin, [])
                side = G.foil_side_pose(far, t, f, args.kang_obj_dir, args.hand_dir)
                r = {"scene": si, "origin": origin, "target": T, "foil": F, "hand": far.hand,
                     "in_all": in_all, "has_side": side is not None}
                tc, fc = G.cell_center(far.objects[t][1]), G.cell_center(far.objects[f][1])
                tip = G.geometry(far, origin, t)["tip"]
                u = ((tc[0] - tip[0]) / math.dist(tip, tc), (tc[1] - tip[1]) / math.dist(tip, tc))
                uf = ((fc[0] - tip[0]) / math.dist(tip, fc), (fc[1] - tip[1]) / math.dist(tip, fc))
                for cond in conds:
                    if (cond in ("near", "touch") and not in_all) or (cond == "foil_side" and side is None):
                        continue
                    if cond in RAY_CONDS:
                        img = G.render(far, origin, t, args.cue, args.kang_obj_dir, args.hand_dir)
                        if cond == "ray_full":
                            img = dashed(img, tip, u, 1.5 * G.CANVAS)
                        elif cond == "ray_half":
                            img = dashed(img, tip, u, 0.5 * max(0.0, math.dist(tip, tc) - G.OBJ_PX / 2))
                        else:
                            img = dashed(img, tip, uf, 1.5 * G.CANVAS)
                    else:
                        img = G.render(far, origin, t, args.cue, args.kang_obj_dir, args.hand_dir,
                                       reach=cond if cond in ("far", "near", "touch") else None,
                                       pose=side if cond == "foil_side" else None)
                    tag = {L: 0.0 for L in layers}
                    ld = 0.0
                    for a, b in ((T, F), (F, T)):
                        enc = vlm.encode(img, G.QUERY.format(cue=cw, first=a, second=b), prefix=G.PREFIX.format(cue=cw))
                        px = torch.tensor([vlm.find_token(enc, T, 0), vlm.find_token(enc, F, 0)])
                        logits, acts = vlm.run_cache(enc, px, layers)  # [nL, 2, d]
                        lp = torch.log_softmax(logits.float(), -1)
                        ld += float(lp[first_tok[T]] - lp[first_tok[F]])
                        for i, L in enumerate(layers):
                            tag[L] += float((acts[i, 0] - acts[i, 1]) @ W[L])
                    r[f"ld_{cond}"] = round(ld, 4)
                    for L in layers:
                        r[f"tag_{cond}_L{L}"] = round(tag[L], 4)
                rows.append(r)
        if args.save_every and (n_sc + 1) % args.save_every == 0:
            save_json({"rows": rows}, path)
    summ = {}
    for cond in conds:
        sub = [r for r in rows if f"ld_{cond}" in r]
        if not sub:
            continue
        s = {"n": len(sub), "behaviour_acc": round(float(np.mean([r[f"ld_{cond}"] > 0 for r in sub])), 4)}
        for L in layers:
            v = np.array([r[f"tag_{cond}_L{L}"] for r in sub])
            s[f"tag_acc_L{L}"] = round(float((v > 0).mean()), 4)
            s[f"tag_mean_L{L}"] = round(float(v.mean()), 4)
        summ[cond] = s
    # on the foil_side subset, also the far condition of the same pairs
    sub = [r for r in rows if r["has_side"]]
    if sub:
        s = {"n": len(sub), "behaviour_acc": round(float(np.mean([r["ld_far"] > 0 for r in sub])), 4)}
        for L in layers:
            s[f"tag_acc_L{L}"] = round(float(np.mean([r[f"tag_far_L{L}"] > 0 for r in sub])), 4)
        summ["far_on_side_set"] = s
    save_json({"rows": rows, "summary": summ, "cue": args.cue, "model": vlm.model_id, "layers": layers}, path)
    print(f"{args.cue}: n={len(rows)}")
    for k, v in summ.items():
        print(f"  {k:18s} {v}")


if __name__ == "__main__":
    main()
