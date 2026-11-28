"""B3 self-amplification: the model's own "pointed at" tag, made louder, without telling it the answer.

The tag is decodable on the names (~.69 for hands) but the answer is near chance, so the model knows more
than it says. Here, at layer L, the two names' activations are projected on the unit tag direction u (from
b2_analyse's name_tag_dirs.pt, fitted on scenes 0-99; scored here on fresh scenes), and their difference
along u is multiplied by alpha around their mean:
    x_i <- x_i + (alpha - 1) * (p_i - m) * u,   p_i = x_i . u,  m = (p_A + p_B) / 2,  i in {name A, name B}
No label is used: whichever name the model already tags more gets more. Conditions per (L, alpha):
  amp_L<L>_a<alpha>     the tag direction
  rand_L<L>_a<alpha>    the same operation on a random unit direction (control)
  ampc_L<L>_a<alpha>    as amp, but each name's projection is first centred, using running means over the
                        previous images only and no labels: minus the mean for its slot (named first /
                        second: the raw projection carries the word position) and minus that name's offset
                        (its mean minus the overall mean: object identity)
Also reported: "readout", the accuracy of the tag itself on these images (p_target > p_foil at L), i.e. the
ceiling a perfect read-out of the tag would reach. --dirs_cue picks whose direction to use (default: the
image's own cue; the arrow's direction is shared across cues). Output: <out>/<model>/gesture_amplify/<cue>.json.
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

from b3_oracle import summary  # noqa: E402
from deixis import gesture as G  # noqa: E402
from deixis.common import base_parser, load_vlm, out_dir, save_json  # noqa: E402


def main():
    p = base_parser(__doc__)
    p.add_argument("--kang_obj_dir", required=True)
    p.add_argument("--hand_dir", required=True)
    p.add_argument("--exclude_hands", default="")
    p.add_argument("--cue", default="photo", choices=["photo", "cartoon", "arrow"])
    p.add_argument("--dirs_cue", default="", help="use this cue's tag direction (default: --cue)")
    p.add_argument("--scene_start", type=int, default=100)
    p.add_argument("--scene_end", type=int, default=160)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--steer_dirs", required=True, help="name_tag_dirs.pt from b2_analyse")
    p.add_argument("--layers", default="20,22")
    p.add_argument("--alphas", default="3,10,30")
    p.add_argument("--save_every", type=int, default=10)
    args = p.parse_args()

    vlm = load_vlm(args)
    vlm.answer_aliases = {}
    od = out_dir(args, "gesture_amplify")
    tag = f"{args.cue}" + (f"_dirs-{args.dirs_cue}" if args.dirs_cue and args.dirs_cue != args.cue else "")
    path = os.path.join(od, f"{tag}.json")
    with open(os.path.join(args.hand_dir, "hands.json")) as f:
        hands = [h for h in sorted(json.load(f)) if h not in set(args.exclude_hands.split(","))]
    names = G.pool(args.kang_obj_dir)
    first_tok = {n: vlm.tok.encode(" " + n, add_special_tokens=False)[0] for n in names}
    last_sub = {n: vlm.tok.tokenize(" " + n)[-1] for n in names}

    def ok_pair(a, b):
        return first_tok[a] != first_tok[b] and last_sub[a] != last_sub[b]

    sd = torch.load(args.steer_dirs, weights_only=False)
    dc = args.dirs_cue or args.cue
    W = {L: sd["dirs"][dc][i].float() for i, L in enumerate(sd["layers"])}
    layers = [int(x) for x in args.layers.split(",") if x]
    missing = [L for L in layers if L not in W]
    if missing:
        raise SystemExit(f"no tag direction at layers {missing}; available {sorted(W)}")
    U = {L: W[L] / W[L].norm() for L in layers}
    gen = torch.Generator().manual_seed(args.seed)
    R = {}
    for L in layers:
        r = torch.randn(U[L].shape, generator=gen)
        R[L] = r / r.norm()
    alphas = [float(x) for x in args.alphas.split(",") if x]
    cw = G.CUE_WORD[args.cue]
    rows = []
    run = {}  # (L, name) / (L, "slot", 0|1) / (L, "all") -> [sum of projections, count], previous images only

    def mean(key, default):
        return run[key][0] / run[key][1] if key in run else default

    def add(key, v):
        s_ = run.setdefault(key, [0.0, 0])
        s_[0] += v
        s_[1] += 1
    for n_sc, si in enumerate(tqdm(range(args.scene_start, args.scene_end), desc=f"amplify {tag}")):
        sc = G.make_scene(si, names, hands, args.kang_obj_dir, args.hand_dir, k=args.k, seed=args.seed)
        rng = random.Random(f"{args.seed}-q-{si}")
        for origin, targets in sc.valid.items():
            for t in targets:
                f = G.foil_index(sc, t, origin, rng, ok_pair)
                T, F = sc.objects[t][0], sc.objects[f][0]
                swap = rng.random() < 0.5
                first, second = (F, T) if swap else (T, F)
                geo = G.geometry(sc, origin, t)
                enc = vlm.encode(G.render(sc, origin, t, args.cue, args.kang_obj_dir, args.hand_dir),
                                 G.QUERY.format(cue=cw, first=first, second=second), prefix=G.PREFIX.format(cue=cw))
                px = torch.tensor([vlm.find_token(enc, T, 0), vlm.find_token(enc, F, 0)])

                def ld(logits):
                    lp = torch.log_softmax(logits.float(), -1)
                    return round(float(lp[first_tok[T]] - lp[first_tok[F]]), 4)

                logits, acts = vlm.run_cache(enc, px, layers)  # [nL, 2, d]
                r = {"scene": si, "origin": origin, "target": T, "foil": F, "target_first": not swap,
                     "tip_nearest_is_target": geo["tip_nearest"] == t, "hand": sc.hand, "base": ld(logits)}
                for i, L in enumerate(layers):
                    x = acts[i]  # [2, d] target name, foil name
                    pr_u = x @ U[L]
                    slots = (0, 1) if not swap else (1, 0)  # slot of the target name, of the foil name
                    m_all = mean((L, "all"), 0.0)
                    mu = torch.tensor([mean((L, "slot", slots[j]), float(pr_u[j])) + mean((L, n), m_all) - m_all
                                       for j, n in enumerate((T, F))])
                    for nm, u in (("amp", U[L]), ("rand", R[L]), ("ampc", U[L])):
                        pr = x @ u
                        if nm == "ampc":
                            pr = pr - mu
                        dev = pr - pr.mean()
                        if nm == "amp":
                            r[f"readout_L{L}"] = round(float(pr[0] - pr[1]), 4)
                        if nm == "ampc":
                            r[f"readoutc_L{L}"] = round(float(pr[0] - pr[1]), 4)
                        for a in alphas:
                            vec = (a - 1) * dev[:, None] * u[None, :]
                            r[f"{nm}_L{L}_a{a:g}"] = ld(vlm.forward(enc, add={L: (px, vec)}))
                    for j, n in enumerate((T, F)):
                        add((L, n), float(pr_u[j]))
                        add((L, "slot", slots[j]), float(pr_u[j]))
                        add((L, "all"), float(pr_u[j]))
                rows.append(r)
        if args.save_every and (n_sc + 1) % args.save_every == 0:
            save_json({"rows": rows}, path)
    keys = [k for k in rows[0] if k == "base" or k.startswith(("amp_", "rand_", "ampc_", "readout"))]
    summ = {k: summary(rows, k) for k in keys}
    save_json({"rows": rows, "summary": summ, "cue": args.cue, "dirs_cue": dc, "model": vlm.model_id,
               "layers": layers, "alphas": alphas, "n": len(rows)}, path)
    print(f"{tag}: n={len(rows)}")
    for k in keys:
        print(f"  {k:16s} {summ[k]}")


if __name__ == "__main__":
    main()
