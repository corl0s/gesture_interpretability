"""B4 representation fine-tuning: learn input-conditioned residual interventions for gesture grounding.

This is the LoReFT (Wu et al., 2024) analogue of b4_finetune.py.  The VLM stays
frozen; each selected decoder residual stream receives a low-rank, learned map at
image and/or text positions.  It uses the same synthetic scenes, forced-prefix
loss, and evaluation JSON as b4_finetune.py.
"""
import json
import os
import random
import sys
import time
from contextlib import contextmanager

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrizations
from tqdm import tqdm

from b4_finetune import parse_layers, summary
from deixis import gesture as G
from deixis.common import base_parser, load_vlm, out_dir, save_json


class LoReFT(nn.Module):
    """h -> h + R.T @ (W @ h + b - R @ h), with orthonormal rows in R."""
    def __init__(self, rank, d):
        super().__init__()
        if rank > d:
            raise ValueError(f"rank ({rank}) must not exceed hidden size ({d})")
        self.R = nn.Parameter(torch.empty(rank, d, dtype=torch.float32))
        nn.init.orthogonal_(self.R)
        # use_trivialization=False: the default keeps a d x d fp32 "base" buffer per block (64 MB at d=4096).
        parametrizations.orthogonal(self, "R", use_trivialization=False)
        # W = R and b = 0 make the initial intervention exactly the identity.
        self.W = nn.Parameter(self.R.detach().clone())
        self.b = nn.Parameter(torch.zeros(rank, dtype=torch.float32))

    def forward(self, h):
        # Parameters intentionally remain fp32 even for a bf16/fp16 base model.
        x = h.float()
        residual = x @ self.W.t() + self.b - x @ self.R.t()
        return h + (residual @ self.R).to(h.dtype)


class ReFTBank(nn.Module):
    def __init__(self, layers, pos, rank, d, share_pos=False):
        super().__init__()
        self.layers, self.pos, self.rank, self.d, self.share_pos = list(layers), pos, rank, d, share_pos
        routes = ["shared"] if share_pos else (["image", "text"] if pos == "both" else [pos])
        self.blocks = nn.ModuleDict({str(L): nn.ModuleDict({route: LoReFT(rank, d) for route in routes})
                                     for L in layers})

    def block(self, layer, route):
        return self.blocks[str(layer)]["shared" if self.share_pos else route]


def _csv(s):
    return [x for x in s.split(",") if x]


def _text_positions(enc, scope="all"):
    """Non-image tokens. scope=all: every one, including the chat/system tokens before the image span
    (which hold attention-sink massive activations). scope=after_image: only the query and answer prefix."""
    all_pos = torch.arange(enc.seq_len)
    keep = torch.ones(enc.seq_len, dtype=torch.bool)
    keep[enc.image_pos] = False
    if scope == "after_image":
        keep[: int(torch.as_tensor(enc.image_pos).max()) + 1] = False
    return all_pos[keep]


@contextmanager
def reft_hooks(vlm, bank, enc, enabled=True):
    """Install VLM-style resid_pre hooks for this encoded input.

    deixis.VLM.hooks uses the same forward-pre-hook convention for its cache,
    patch, and add interventions.  This local variant needs a callable learned
    transformation rather than a fixed vector.
    """
    if not enabled:
        yield
        return
    positions = {"image": enc.image_pos, "text": _text_positions(enc, getattr(bank, "text_scope", "all"))}
    routes = ["image", "text"] if bank.pos == "both" else [bank.pos]
    handles = []

    def make(layer):
        def pre_hook(module, args, kwargs):
            hs = args[0] if args else kwargs["hidden_states"]
            out = hs
            for route in routes:
                pos = positions[route].to(hs.device)
                if not len(pos):
                    continue
                if out is hs:
                    out = hs.clone()
                out[0, pos] = bank.block(layer, route)(out[0, pos])
            if args:
                return (out,) + tuple(args[1:]), kwargs
            kwargs["hidden_states"] = out
            return args, kwargs
        return pre_hook

    for L in bank.layers:
        handles.append(vlm._module(L).register_forward_pre_hook(make(L), with_kwargs=True))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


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
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--alpha", type=float, default=16, help="accepted for b4_finetune CLI compatibility; unused")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--n_samples", type=int, default=4000)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--tag", default="reft_r4")
    p.add_argument("--skip_eval_before", action="store_true")
    p.add_argument("--train_conds", default="far")
    p.add_argument("--eval_conds", default="far,foil_side,near")
    p.add_argument("--reft_layers", default="12-21", help="resid_pre layers, e.g. 12-21")
    p.add_argument("--reft_pos", choices=("image", "text", "both"), default="both")
    p.add_argument("--share_pos", action="store_true", help="share each layer's map across image and text positions")
    p.add_argument("--text_scope", choices=("all", "after_image"), default="all",
                   help="text positions to edit: all non-image tokens, or only those after the image")
    p.add_argument("--diag", action="store_true", help="print residual norms and bank grad norm for the first updates")
    p.add_argument("--load", default="", help="saved reft.pt to load")
    p.add_argument("--eval_only", action="store_true")
    args = p.parse_args()
    if args.eval_only and not args.load:
        p.error("--eval_only requires --load")
    eval_conds, train_conds = _csv(args.eval_conds), _csv(args.train_conds)

    vlm = load_vlm(args)
    vlm.answer_aliases = {}
    od = os.path.join(out_dir(args, "gesture_ft"), args.tag)
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(args.hand_dir, "hands.json")) as f:
        hands = [h for h in sorted(json.load(f)) if h not in set(_csv(args.exclude_hands))]
    train_hands = set(hands[: max(1, len(hands) // 2)])
    names = G.pool(args.kang_obj_dir)
    first_tok = {n: vlm.tok.encode(" " + n, add_special_tokens=False)[0] for n in names}
    last_sub = {n: vlm.tok.tokenize(" " + n)[-1] for n in names}

    def ok_pair(a, b):
        return first_tok[a] != first_tok[b] and last_sub[a] != last_sub[b]

    for prm in vlm.model.parameters():
        prm.requires_grad_(False)
    if args.load:
        saved = torch.load(args.load, map_location="cpu", weights_only=False)
        reft_layers = list(saved["layers"])
        pos, rank, d = saved["pos"], saved["rank"], saved["d"]
        bank = ReFTBank(reft_layers, pos, rank, d, saved.get("share_pos", False))
        sd = {k: v for k, v in saved["state_dict"].items() if not k.endswith(".base")}  # old trivialization buffers
        bank.load_state_dict(sd)
        bank.text_scope = saved.get("text_scope", "all")
    else:
        reft_layers = parse_layers(args.reft_layers, vlm.n_layers)
        if not reft_layers or min(reft_layers) < 0 or max(reft_layers) >= vlm.n_layers:
            p.error(f"--reft_layers must be within 0-{vlm.n_layers - 1}")
        bank = ReFTBank(reft_layers, args.reft_pos, args.rank, vlm.d_model, args.share_pos)
        bank.text_scope = args.text_scope
    bank.to(vlm.device)
    params = list(bank.parameters())
    print(f"LoReFT: layers {reft_layers[0]}-{reft_layers[-1]} ({len(reft_layers)}), pos={bank.pos}, "
          f"rank={bank.rank}, {sum(q.numel() for q in params):,} trainable params; "
          f"train hands {sorted(train_hands)}; train conds {train_conds}; eval conds {eval_conds}")

    def evaluate(label):
        rows = []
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
                            poses["foil_side_wide"] = G.foil_side_pose(sc, t, f, args.kang_obj_dir, args.hand_dir, gap=170.0)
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
                                               reach=cond if cond in ("near", "touch") else None, pose=poses.get(cond))
                                enc = vlm.encode(img, G.QUERY.format(cue=cw, first=first, second=second),
                                                 prefix=G.PREFIX.format(cue=cw))
                                with reft_hooks(vlm, bank, enc, enabled=(label == "after")):
                                    out = vlm.model(**enc.inputs, use_cache=False, logits_to_keep=1)
                                lp = torch.log_softmax(out.logits[0, -1].float(), -1)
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
        _, res["before"] = evaluate("before")
        save_json(res, os.path.join(od, "eval.json"))
    if args.eval_only:
        _, res["after"] = evaluate("after")
        save_json(res, os.path.join(od, "eval.json"))
        return

    tcues, rr, pool = _csv(args.train_cues), random.Random(args.seed + 1), []
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    n_upd = max(1, args.n_samples // args.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * max(0.0, 1 - s / n_upd))
    vlm.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    vlm.model.train()
    log, run_loss, run_acc, t0, si_next = [], [], [], time.time(), args.train_start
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
        cue, cw = rr.choice(tcues), None
        cw = G.CUE_WORD[cue]
        tcond = rr.choice(train_conds) if len(train_conds) > 1 else train_conds[0]
        reach, pose = ("near", None) if tcond == "near" and near_ok else (None, None)
        if tcond == "foil_side":
            pose = G.foil_side_pose(sc, t, f, args.kang_obj_dir, args.hand_dir)
        enc = vlm.encode(G.render(sc, origin, t, cue, args.kang_obj_dir, args.hand_dir, reach=reach, pose=pose),
                         G.QUERY.format(cue=cw, first=first, second=second), prefix=G.PREFIX.format(cue=cw))
        if args.diag and step < 2:
            norms = {}
            def _probe(layer):
                def f(module, a, kw):
                    hs = (a[0] if a else kw["hidden_states"])[0].float().norm(dim=-1)
                    tp = _text_positions(enc, bank.text_scope).to(hs.device)
                    norms[layer] = {"img_med": float(hs[enc.image_pos].median()), "txt_med": float(hs[tp].median()),
                                    "txt_max": float(hs[tp].max()), "all_max": float(hs.max()),
                                    "argmax": int(hs.argmax())}
                return f
            hh = [vlm._module(L).register_forward_pre_hook(_probe(L), with_kwargs=True) for L in reft_layers[:1] + reft_layers[-1:]]
            with torch.no_grad():
                vlm.model(**enc.inputs, use_cache=False, logits_to_keep=1)
            for h_ in hh:
                h_.remove()
            print({"resid_norms": norms, "image_span": [int(torch.as_tensor(enc.image_pos).min()),
                                                        int(torch.as_tensor(enc.image_pos).max())],
                   "seq_len": enc.seq_len}, flush=True)
        with torch.enable_grad(), reft_hooks(vlm, bank, enc):
            out = vlm.model(**enc.inputs, use_cache=False, logits_to_keep=1)
            lg = out.logits[0, -1].float()
            loss = nn.functional.cross_entropy(lg[None], torch.tensor([first_tok[T]], device=lg.device))
            (loss / args.accum).backward()
        run_loss.append(float(loss))
        run_acc.append(float(lg[first_tok[T]] > lg[first_tok[F]]))
        if (step + 1) % args.accum == 0:
            gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if args.diag and step < 20 * args.accum:
                with torch.no_grad():
                    W0 = bank.block(reft_layers[0], "shared" if bank.share_pos else
                                    ("text" if bank.pos != "image" else "image"))
                    print({"upd": (step + 1) // args.accum, "loss": round(float(loss), 4), "grad_norm": float(gnorm),
                           "W_minus_R": float((W0.W - W0.R).norm()), "b": float(W0.b.norm())}, flush=True)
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
    torch.save({"state_dict": bank.cpu().state_dict(), "layers": reft_layers, "pos": bank.pos,
                "rank": bank.rank, "d": bank.d, "share_pos": bank.share_pos, "text_scope": bank.text_scope},
               os.path.join(od, "reft.pt"))
    bank.to(vlm.device)
    _, res["after"] = evaluate("after")
    res["train_log"] = log
    save_json(res, os.path.join(od, "eval.json"))
    for k in res["after"]:
        b = res.get("before", {}).get(k, {})
        print(f"  {k:34s} before {b.get('acc')} (bal {b.get('acc_order_balanced')}) -> after {res['after'][k].get('acc')} "
              f"(bal {res['after'][k].get('acc_order_balanced')}) n={res['after'][k].get('n')}")


if __name__ == "__main__":
    main()
