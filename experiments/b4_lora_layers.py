"""B4 LoRA localisation: which layers of the fine-tune carry the fix?

Loads lora.pt (b4_finetune) and enables the adapters only in a range of language layers, then scores
far and foil_side (b3_reach) for one cue, both name orders summed (cancels the first-named bias):
  none, all, and each window of --window layers (0-5, 6-11, ...), plus cumulative "up to L" and "from L"
for L in --cuts. Also prints the norm of the adapter update ||B A|| (scaled) per layer and module.
--pos_sets all,win_12-17 adds "<set>@image" / "<set>@text": the adapters act only at the image-token / text
positions (does the fine-tune change how the image is encoded, or how the text reads it?). --only keeps a
comma list of set names. Adapters trained with --lora_layers are loaded into their own layers.
Output: <out>/<model>/gesture_ft/<tag>/lora_layers_<cue>.json.
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
from tqdm import tqdm

from b4_finetune import add_lora  # noqa: E402
from deixis import gesture as G  # noqa: E402
from deixis.common import base_parser, load_vlm, out_dir, save_json  # noqa: E402

MODS = ("q_proj", "k_proj", "v_proj", "o_proj")


def main():
    p = base_parser(__doc__)
    p.add_argument("--kang_obj_dir", required=True)
    p.add_argument("--hand_dir", required=True)
    p.add_argument("--exclude_hands", default="")
    p.add_argument("--cue", default="photo", choices=["photo", "cartoon", "arrow"])
    p.add_argument("--scene_start", type=int, default=100)
    p.add_argument("--scene_end", type=int, default=120)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--lora", required=True)
    p.add_argument("--tag", default="lora_r8")
    p.add_argument("--window", type=int, default=6)
    p.add_argument("--cuts", default="18,22,26")
    p.add_argument("--save_every", type=int, default=10)
    p.add_argument("--pos_sets", default="", help="e.g. all,win_12-17: also <set>@image and <set>@text")
    p.add_argument("--only", default="", help="comma list of set names to run (default all)")
    args = p.parse_args()

    vlm = load_vlm(args)
    vlm.answer_aliases = {}
    od = os.path.join(out_dir(args, "gesture_ft"), args.tag)
    os.makedirs(od, exist_ok=True)
    path = os.path.join(od, f"lora_layers_{args.cue}{'_pos' if args.pos_sets else ''}.json")
    ls = torch.load(args.lora, weights_only=False)
    lm = vlm.model.model.language_model
    mods = add_lora(lm, ls["rank"], ls["alpha"], layers=ls.get("layers"))
    assert len(mods) == len(ls["A"])
    for m, A, B in zip(mods, ls["A"], ls["B"]):
        m.A.data.copy_(A.to(m.A.device))
        m.B.data.copy_(B.to(m.B.device))
    nL = vlm.n_layers
    norms = {}
    for i, m in enumerate(mods):
        L, n = m.layer, MODS[i % len(MODS)]
        norms.setdefault(L, {})[n] = round(float(torch.linalg.matrix_norm((m.B @ m.A).float() * m.scale, ord=2)), 4)
    print("adapter spectral norm per layer (q,k,v,o):")
    for L in sorted(norms):
        print(f"  L{L:2d} " + " ".join(f"{norms[L][n]:.3f}" for n in MODS))

    def enable(layers, where=None, enc=None):
        mask = None
        if where is not None:
            img = torch.zeros(enc.seq_len)
            img[enc.image_pos] = 1.0
            mask = img if where == "image" else 1.0 - img
        for m in mods:
            m.enabled = m.layer in layers
            m.mask = mask

    sets = {"none": set(), "all": set(range(nL))}
    for s in range(0, nL, args.window):
        sets[f"win_{s}-{min(nL, s + args.window) - 1}"] = set(range(s, min(nL, s + args.window)))
    for c in [int(x) for x in args.cuts.split(",") if x]:
        sets[f"upto_{c - 1}"] = set(range(0, c))
        sets[f"from_{c}"] = set(range(c, nL))
    for name in [x for x in args.pos_sets.split(",") if x]:
        sets[f"{name}@image"] = sets[name]
        sets[f"{name}@text"] = sets[name]
    if args.only:
        sets = {k: v for k, v in sets.items() if k in set(args.only.split(","))}
    print("sets:", list(sets))

    with open(os.path.join(args.hand_dir, "hands.json")) as f:
        hands = [h for h in sorted(json.load(f)) if h not in set(args.exclude_hands.split(","))]
    names = G.pool(args.kang_obj_dir)
    first_tok = {n: vlm.tok.encode(" " + n, add_special_tokens=False)[0] for n in names}
    last_sub = {n: vlm.tok.tokenize(" " + n)[-1] for n in names}

    def ok_pair(a, b):
        return first_tok[a] != first_tok[b] and last_sub[a] != last_sub[b]

    cw = G.CUE_WORD[args.cue]
    rows = []
    for n_sc, si in enumerate(tqdm(range(args.scene_start, args.scene_end), desc=f"lora layers {args.cue}")):
        sc = G.make_scene(si, names, hands, args.kang_obj_dir, args.hand_dir, k=args.k, seed=args.seed)
        rng = random.Random(f"{args.seed}-q-{si}")
        for origin, targets in sc.valid.items():
            for t in targets:
                f = G.foil_index(sc, t, origin, rng, ok_pair)
                rng.random()
                T, F = sc.objects[t][0], sc.objects[f][0]
                side = G.foil_side_pose(sc, t, f, args.kang_obj_dir, args.hand_dir)
                r = {"scene": si, "origin": origin, "hand": sc.hand}
                for cond in ("far", "foil_side"):
                    if cond == "foil_side" and side is None:
                        continue
                    img = G.render(sc, origin, t, args.cue, args.kang_obj_dir, args.hand_dir,
                                   pose=side if cond == "foil_side" else None)
                    encs = [vlm.encode(img, G.QUERY.format(cue=cw, first=a, second=b), prefix=G.PREFIX.format(cue=cw))
                            for a, b in ((T, F), (F, T))]
                    for name, ly in sets.items():
                        where = name.split("@")[1] if "@" in name else None
                        ld = 0.0
                        for enc in encs:
                            enable(ly, where, enc)
                            lp = torch.log_softmax(vlm.forward(enc).float(), -1)
                            ld += float(lp[first_tok[T]] - lp[first_tok[F]])
                        r[f"{cond}/{name}"] = round(ld, 4)
                rows.append(r)
        if args.save_every and (n_sc + 1) % args.save_every == 0:
            save_json({"rows": rows}, path)
    summ = {}
    for cond in ("far", "foil_side"):
        for name in sets:
            v = [r[f"{cond}/{name}"] for r in rows if f"{cond}/{name}" in r]
            if v:
                summ[f"{cond}/{name}"] = {"n": len(v), "acc": round(float(np.mean(np.array(v) > 0)), 4),
                                          "median_ld": round(float(np.median(v)), 4)}
    save_json({"rows": rows, "summary": summ, "norms": norms, "model": vlm.model_id, "cue": args.cue}, path)
    for k, v in summ.items():
        print(f"  {k:24s} {v}")


if __name__ == "__main__":
    main()
