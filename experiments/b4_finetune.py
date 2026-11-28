"""B4 fine-tune: can a small LoRA teach the model to follow the pointing ray (Kang et al. also fine-tune)?

Training: far-setting images (the fingertip stops short; B1 geometry) from scenes --train_start.. (disjoint from
every scene used for analysis, 0-300), cues --train_cues (default photo, cartoon: the arrow is held out), hands
of the first half (sorted; the rest are held out), both name orders at random; loss = cross-entropy of the
target's first token after the forced prefix. LoRA (rank --rank) on q/k/v/o of every language layer, written
here (no peft); vision tower and base weights frozen.
Evaluation before and after, scenes --eval_start..--eval_end, every cue:
  far        the B1 setting
  foil_side  fingertip next to the foil but pointing at the target (b3_reach): above .5 only if the model
             follows the direction, not the object nearest the finger
  near       fingertip close to the target (should stay high)
reported overall and split by seen / held-out hands. Saves lora.pt (adapter weights) for later analysis.
--train_conds far,near,foil_side mixes in placements where the fingertip is NOT nearest the target (direction
training); --eval_conds adds touch and foil_side_wide (fingertip 170 px from the foil, unseen distance);
--lora_layers 12-17 puts adapters only in those layers (localisation by training).
Output: <out>/<model>/gesture_ft/<tag>/{eval.json, lora.pt, train_log.json}.
"""
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from deixis import gesture as G
from deixis.common import base_parser, load_vlm, out_dir, save_json


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        self.scale = alpha / r
        self.enabled = True
        self.mask = None  # optional float [seq]: the update is applied only where mask = 1
        self.layer = -1

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        d = (x.float() @ self.A.t()) @ self.B.t() * self.scale
        if self.mask is not None:
            d = d * self.mask.to(d.device)[:, None]
        return y + d.to(y.dtype)


def parse_layers(s, n):
    """'' -> all n layers; '12-17' or '0,2,4' or '0-5,12-17' -> sorted list."""
    if not s:
        return list(range(n))
    out = set()
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        elif part:
            out.add(int(part))
    return sorted(out)


def add_lora(lm, r, alpha, names=("q_proj", "k_proj", "v_proj", "o_proj"), layers=None):
    mods = []
    keep = set(range(len(lm.layers))) if layers is None else set(layers)
    for L, layer in enumerate(lm.layers):
        if L not in keep:
            continue
        for n in names:
            m = LoRALinear(getattr(layer.self_attn, n), r, alpha)
            m.layer = L
            setattr(layer.self_attn, n, m)
            mods.append(m)
    return mods


def summary(rows, key):
    rows = [r for r in rows if r.get(key) is not None]
    if not rows:
        return {"n": 0}
    ld = np.array([r[key] for r in rows])
    tf = np.array([r["target_first"] for r in rows])
    c = ld > 0
    return {"n": len(rows), "acc": round(float(c.mean()), 4),
            "acc_order_balanced": round(float((c[tf].mean() + c[~tf].mean()) / 2), 4) if tf.any() and (~tf).any() else None,
            "pick_first_named": round(float((c == tf).mean()), 4), "median_ld": round(float(np.median(ld)), 4)}


def main():
    p = base_parser(__doc__)
    p.add_argument("--kang_obj_dir", required=True)
    p.add_argument("--hand_dir", required=True)
    p.add_argument("--exclude_hands", default="")
    p.add_argument("--train_cues", default="photo,cartoon")
    p.add_argument("--train_start", type=int, default=300)
    p.add_argument("--train_end", type=int, default=2000)
    p.add_argument("--eval_start", type=int, default=100)
    p.add_argument("--eval_end", type=int, default=160)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--n_samples", type=int, default=4000)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--tag", default="lora_r8")
    p.add_argument("--skip_eval_before", action="store_true")
    p.add_argument("--train_conds", default="far",
                   help="placements sampled uniformly in training: far, near, foil_side (fingertip next to the "
                        "foil, pointing at the target: breaks the 'nearest the fingertip' shortcut)")
    p.add_argument("--eval_conds", default="far,foil_side,near",
                   help="also touch, foil_side_wide (fingertip 170 px from the foil; training uses 110)")
    p.add_argument("--lora_layers", default="", help="adapters only in these layers, e.g. 12-17 (default all)")
    args = p.parse_args()
    eval_conds = [c for c in args.eval_conds.split(",") if c]
    train_conds = [c for c in args.train_conds.split(",") if c]

    vlm = load_vlm(args)
    vlm.answer_aliases = {}
    od = os.path.join(out_dir(args, "gesture_ft"), args.tag)
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(args.hand_dir, "hands.json")) as f:
        hands = [h for h in sorted(json.load(f)) if h not in set(args.exclude_hands.split(","))]
    train_hands = set(hands[: max(1, len(hands) // 2)])
    names = G.pool(args.kang_obj_dir)
    first_tok = {n: vlm.tok.encode(" " + n, add_special_tokens=False)[0] for n in names}
    last_sub = {n: vlm.tok.tokenize(" " + n)[-1] for n in names}

    def ok_pair(a, b):
        return first_tok[a] != first_tok[b] and last_sub[a] != last_sub[b]

    lm = vlm.model.model.language_model
    for prm in vlm.model.parameters():
        prm.requires_grad_(False)
    lora_layers = parse_layers(args.lora_layers, len(lm.layers))
    loras = add_lora(lm, args.rank, args.alpha, layers=lora_layers)
    params = [q for m in loras for q in (m.A, m.B)]
    print(f"LoRA: {len(loras)} modules in layers {lora_layers[0]}-{lora_layers[-1]} ({len(lora_layers)}), "
          f"{sum(q.numel() for q in params) / 1e6:.2f}M params; train hands {sorted(train_hands)}; "
          f"train conds {train_conds}; eval conds {eval_conds}")

    def set_lora(on):
        for m in loras:
            m.enabled = on

    # ------------------------------------------------------------------ eval
    def evaluate(label):
        rows = []
        set_lora(label == "after")
        with torch.no_grad():
            for si in tqdm(range(args.eval_start, args.eval_end), desc=f"eval {label}"):
                sc = G.make_scene(si, names, hands, args.kang_obj_dir, args.hand_dir, k=args.k, seed=args.seed)
                near_sc = G.make_scene(si, names, hands, args.kang_obj_dir, args.hand_dir, k=args.k, seed=args.seed,
                                       reaches=("far", "near"))
                touch_sc = G.make_scene(si, names, hands, args.kang_obj_dir, args.hand_dir, k=args.k, seed=args.seed,
                                        reaches=("far", "touch")) if "touch" in eval_conds else None
                rng = random.Random(f"{args.seed}-q-{si}")
                for origin, targets in sc.valid.items():
                    for t in targets:
                        f = G.foil_index(sc, t, origin, rng, ok_pair)
                        swap = rng.random() < 0.5
                        T, F = sc.objects[t][0], sc.objects[f][0]
                        first, second = (F, T) if swap else (T, F)
                        poses = {"foil_side": G.foil_side_pose(sc, t, f, args.kang_obj_dir, args.hand_dir)}
                        if "foil_side_wide" in eval_conds:
                            poses["foil_side_wide"] = G.foil_side_pose(sc, t, f, args.kang_obj_dir, args.hand_dir,
                                                                       gap=170.0)
                        ok = {"near": t in near_sc.valid.get(origin, []),
                              "touch": touch_sc is not None and t in touch_sc.valid.get(origin, [])}
                        for cue in ("photo", "cartoon", "arrow"):
                            cw = G.CUE_WORD[cue]
                            r = {"scene": si, "origin": origin, "cue": cue, "target_first": not swap,
                                 "hand": sc.hand, "seen_hand": sc.hand in train_hands}
                            for cond in eval_conds:
                                if (cond in poses and poses[cond] is None) or (cond in ok and not ok[cond]):
                                    r[cond] = None
                                    continue
                                img = G.render(sc, origin, t, cue, args.kang_obj_dir, args.hand_dir,
                                               reach=cond if cond in ("near", "touch") else None,
                                               pose=poses.get(cond))
                                enc = vlm.encode(img, G.QUERY.format(cue=cw, first=first, second=second),
                                                 prefix=G.PREFIX.format(cue=cw))
                                lp = torch.log_softmax(vlm.forward(enc).float(), -1)
                                r[cond] = round(float(lp[first_tok[T]] - lp[first_tok[F]]), 4)
                            rows.append(r)
        out = {}
        for cue in ("photo", "cartoon", "arrow"):
            for cond in eval_conds:
                rc = [r for r in rows if r["cue"] == cue]
                out[f"{cue}/{cond}"] = summary(rc, cond)
                if cue == "photo":
                    out[f"{cue}/{cond}/seen_hands"] = summary([r for r in rc if r["seen_hand"]], cond)
                    out[f"{cue}/{cond}/heldout_hands"] = summary([r for r in rc if not r["seen_hand"]], cond)
        return rows, out

    res = {"args": vars(args), "train_hands": sorted(train_hands)}
    if not args.skip_eval_before:
        rows_b, res["before"] = evaluate("before")
        save_json(res, os.path.join(od, "eval.json"))

    # ------------------------------------------------------------------ train
    tcues = [c for c in args.train_cues.split(",") if c]
    rr = random.Random(args.seed + 1)
    pool = []  # (scene, origin, t) with a seen hand, built lazily
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    n_upd = args.n_samples // args.accum
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * max(0.0, 1 - s / n_upd))
    vlm.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    vlm.model.train()
    set_lora(True)
    log, run_loss, run_acc, t0 = [], [], [], time.time()
    si_next = args.train_start
    pbar = tqdm(range(args.n_samples), desc="train")
    for step in pbar:
        while not pool:
            if si_next >= args.train_end:
                si_next = args.train_start
            sc = G.make_scene(si_next, names, hands, args.kang_obj_dir, args.hand_dir, k=args.k, seed=args.seed)
            si_next += 1
            if sc.hand not in train_hands:
                continue
            nsc = (G.make_scene(si_next - 1, names, hands, args.kang_obj_dir, args.hand_dir, k=args.k,
                                seed=args.seed, reaches=("far", "near")) if "near" in train_conds else None)
            pool = [(sc, o, t, nsc is not None and t in nsc.valid.get(o, [])) for o, ts in sc.valid.items() for t in ts]
            rr.shuffle(pool)
        sc, origin, t, near_ok = pool.pop()
        f = G.foil_index(sc, t, origin, rr, ok_pair)
        T, F = sc.objects[t][0], sc.objects[f][0]
        first, second = (T, F) if rr.random() < 0.5 else (F, T)
        cue = rr.choice(tcues)
        cw = G.CUE_WORD[cue]
        tcond = rr.choice(train_conds) if len(train_conds) > 1 else train_conds[0]
        reach, pose = None, None
        if tcond == "near" and near_ok:
            reach = "near"
        elif tcond == "foil_side":
            pose = G.foil_side_pose(sc, t, f, args.kang_obj_dir, args.hand_dir)  # None -> far
        enc = vlm.encode(G.render(sc, origin, t, cue, args.kang_obj_dir, args.hand_dir, reach=reach, pose=pose),
                         G.QUERY.format(cue=cw, first=first, second=second), prefix=G.PREFIX.format(cue=cw))
        with torch.enable_grad():
            out = vlm.model(**enc.inputs, use_cache=False, logits_to_keep=1)
            lg = out.logits[0, -1].float()
            loss = nn.functional.cross_entropy(lg[None], torch.tensor([first_tok[T]], device=lg.device))
            (loss / args.accum).backward()
        run_loss.append(float(loss))
        run_acc.append(float(lg[first_tok[T]] > lg[first_tok[F]]))
        if (step + 1) % args.accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
        if (step + 1) % 200 == 0:
            e = {"step": step + 1, "loss": round(float(np.mean(run_loss)), 4), "acc": round(float(np.mean(run_acc)), 4),
                 "lr": sched.get_last_lr()[0], "min": round((time.time() - t0) / 60, 1)}
            log.append(e)
            pbar.set_postfix(loss=e["loss"], acc=e["acc"])
            print(e, flush=True)
            run_loss, run_acc = [], []
            save_json(log, os.path.join(od, "train_log.json"))
    vlm.model.eval()
    torch.save({"rank": args.rank, "alpha": args.alpha, "modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
                "layers": lora_layers,
                "A": [m.A.detach().cpu() for m in loras], "B": [m.B.detach().cpu() for m in loras]},
               os.path.join(od, "lora.pt"))
    rows_a, res["after"] = evaluate("after")
    res["train_log"] = log
    save_json(res, os.path.join(od, "eval.json"))
    for k in res["after"]:
        b = res.get("before", {}).get(k, {})
        print(f"  {k:34s} before {b.get('acc')} (bal {b.get('acc_order_balanced')}) -> after {res['after'][k].get('acc')} "
              f"(bal {res['after'][k].get('acc_order_balanced')}) n={res['after'][k].get('n')}")


if __name__ == "__main__":
    main()
