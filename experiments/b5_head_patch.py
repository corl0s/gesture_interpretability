"""B5 step A/B: patch single attention-head outputs from far (CLEAN) into foil-side (CORRUPT) images.

Pairs follow b3_region_patch exactly (same scene, hand, origin and target; only the fingertip placement differs;
kept when CLEAN is right and CORRUPT is wrong, unless --all_pairs). LD is the order-balanced
logP(target) - logP(foil), summed over both name orders.

A head intervention replaces that head's slice of self_attn.o_proj's input (the head output before mixing) at the
query positions --positions ("prefix" = forced answer prefix incl. the last token; "after_image" = every text token
after the image). Reported per pair:
  restored = (LD_patched - LD_corrupt) / (LD_clean - LD_corrupt)            (clean -> corrupt, sufficiency)
For the top-k heads, a per-layer matched random set and an any-layer random set, also the reverse
  induced  = (LD_clean - LD_clean_with_corrupt_heads) / (LD_clean - LD_corrupt)   (corrupt -> clean)
Step B: eager-attention readout for ALL heads in --layers: mean attention from the prefix tokens and from the last token
to the TIP disc, the TARGET box and the FOIL box, in CLEAN and CORRUPT images.
"""
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
from tqdm import tqdm

from b3_region_patch import _disk_overlap, _load_lora, _positions_from_pred, _prefix_positions, _rect_overlap
from b4_finetune import parse_layers
from deixis import gesture as G
from deixis.common import base_parser, load_vlm, out_dir, save_json


def stats(xs):
    xs = np.asarray([x for x in xs if np.isfinite(x)], dtype=float)
    if not len(xs):
        return {"n": 0, "median": None, "iqr": None, "mean": None}
    return {"n": int(len(xs)), "median": round(float(np.median(xs)), 4),
            "iqr": [round(float(np.percentile(xs, 25)), 4), round(float(np.percentile(xs, 75)), 4)],
            "mean": round(float(np.mean(xs)), 4)}


def tips(sc, origin, t, pose):
    """Fingertip pixel positions: CLEAN (far, aimed at the target from the origin) and CORRUPT (foil-side pose)."""
    tc = G.cell_center(sc.objects[t][1])
    base = G.cue_base(G.ORIGINS[origin], tc)
    d = math.dist(base, tc)
    clean = (base[0] + (tc[0] - base[0]) / d * G.LEN, base[1] + (tc[1] - base[1]) / d * G.LEN)
    d2 = math.dist(pose[0], pose[1])
    corrupt = (pose[0][0] + (pose[1][0] - pose[0][0]) / d2 * G.LEN, pose[0][1] + (pose[1][1] - pose[0][1]) / d2 * G.LEN)
    return clean, corrupt


def main():
    p = base_parser(__doc__)
    p.add_argument("--kang_obj_dir", required=True)
    p.add_argument("--hand_dir", required=True)
    p.add_argument("--exclude_hands", default="")
    p.add_argument("--cue", default="photo", choices=["photo", "cartoon", "arrow"])
    p.add_argument("--scene_start", type=int, default=100)
    p.add_argument("--scene_end", type=int, default=200)
    p.add_argument("--max_pairs", type=int, default=60)
    p.add_argument("--all_pairs", action="store_true", help="do not require CLEAN right and CORRUPT wrong")
    p.add_argument("--layers", default="12-30")
    p.add_argument("--positions", default="prefix", choices=["prefix", "after_image"])
    p.add_argument("--min_gap", type=float, default=1.0)
    p.add_argument("--top_k", type=int, default=10)
    p.add_argument("--eval_heads", default="", help="held-out test: comma list L:h; skips the single-head grid and only "
                   "evaluates this set (plus matched/any random sets) on these pairs")
    p.add_argument("--n_obj", type=int, default=5, help="objects per scene (b3 scripts' --k)")
    p.add_argument("--tip_radius", type=float, default=64.0)
    p.add_argument("--no_attention", action="store_true")
    p.add_argument("--lora", default="")
    p.add_argument("--out_tag", default="")
    p.add_argument("--save_every", type=int, default=5)
    args = p.parse_args()
    vlm = load_vlm(args); vlm.answer_aliases = {}
    layers = parse_layers(args.layers, vlm.n_layers)
    if not layers or min(layers) < 0 or max(layers) >= vlm.n_layers:
        p.error(f"--layers must be decoder layers in [0, {vlm.n_layers - 1}]")
    if args.lora:
        print(f"loaded LoRA {args.lora}: {len(_load_lora(vlm, args.lora))} modules")
    lm = vlm.model.model.language_model
    H = lm.config.num_attention_heads
    dh = lm.layers[layers[0]].self_attn.o_proj.in_features // H
    od = out_dir(args, "gesture_headpatch"); path = os.path.join(od, f"{args.cue}_{args.positions}{args.out_tag}.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    rows, skipped = old.get("rows", []), old.get("skipped", {"gap": 0, "filter": 0, "pose": 0})
    done = {r["pair"] for r in rows}
    cur = {"cache": None, "src": None, "heads": {}, "pos": None}

    def hook(L):
        def pre(module, a):
            x = a[0]
            if cur["cache"] is not None:
                cur["cache"][L] = x[0, cur["pos"]].detach().clone()
            hs = cur["heads"].get(L, ())
            if not hs:
                return None
            y = x.clone(); src = cur["src"][L].to(x.device, x.dtype)
            for h in hs:
                y[0, cur["pos"], h * dh:(h + 1) * dh] = src[:, h * dh:(h + 1) * dh]
            return (y,) + tuple(a[1:])
        return pre
    handles = [lm.layers[L].self_attn.o_proj.register_forward_pre_hook(hook(L)) for L in layers]

    def run(enc, pos, ids, cache=None, src=None, heads=None):
        cur.update(cache=cache, src=src, heads=heads or {}, pos=pos.to(vlm.device))
        try:
            z = torch.log_softmax(vlm.forward(enc).float(), -1)
        finally:
            cur.update(cache=None, src=None, heads={}, pos=None)
        return float(z[ids[0]] - z[ids[1]])

    with open(os.path.join(args.hand_dir, "hands.json")) as f:
        hands = [x for x in sorted(json.load(f)) if x not in set(filter(None, args.exclude_hands.split(",")))]
    names = G.pool(args.kang_obj_dir)
    first = {n: vlm.tok.encode(" " + n, add_special_tokens=False)[0] for n in names}
    last = {n: vlm.tok.tokenize(" " + n)[-1] for n in names}
    ok = lambda a, b: first[a] != first[b] and last[a] != last[b]
    cw = G.CUE_WORD[args.cue]; prefix = G.PREFIX.format(cue=cw)

    def build(sc, origin, t, f, pose):
        """Encodings, query positions and LD ids for both name orders."""
        T, F = sc.objects[t][0], sc.objects[f][0]
        ci = G.render(sc, origin, t, args.cue, args.kang_obj_dir, args.hand_dir)
        xi = G.render(sc, origin, t, args.cue, args.kang_obj_dir, args.hand_dir, pose=pose)
        out = []
        for a, b in ((T, F), (F, T)):
            q = G.QUERY.format(cue=cw, first=a, second=b)
            clean, corrupt = vlm.encode(ci, q, prefix=prefix), vlm.encode(xi, q, prefix=prefix)
            assert torch.equal(clean.inputs["input_ids"], corrupt.inputs["input_ids"])
            pos = _prefix_positions(vlm, corrupt, prefix) if args.positions == "prefix" else vlm.text_positions(corrupt)
            out.append({"clean": clean, "corrupt": corrupt, "pos": pos, "ids": (first[T], first[F])})
        return T, F, out

    def save(final=False, summary=None):
        save_json({"rows": rows, "summary": summary, "skipped": skipped, "model": vlm.model_id, "cue": args.cue,
                   "layers": layers, "positions": args.positions, "min_gap": args.min_gap, "top_k": args.top_k,
                   "tip_radius": args.tip_radius, "all_pairs": args.all_pairs, "final": final}, path)

    def pair_stream():
        for si in range(args.scene_start, args.scene_end):
            sc = G.make_scene(si, names, hands, args.kang_obj_dir, args.hand_dir, k=args.n_obj, seed=args.seed)
            rng = random.Random(f"{args.seed}-q-{si}")
            for origin, targets in sc.valid.items():
                for t in targets:
                    f = G.foil_index(sc, t, origin, rng, ok); rng.random()  # b3_reach pair-stream convention
                    yield si, sc, origin, t, f

    # ---- step A: single-head grid
    n_new = len(rows)
    for si, sc, origin, t, f in tqdm(pair_stream(), desc="head patch"):
        if args.max_pairs and n_new >= args.max_pairs:
            break
        key = f"{si}:{origin}:{t}:{f}"
        if key in done:
            continue
        pose = G.foil_side_pose(sc, t, f, args.kang_obj_dir, args.hand_dir)
        if pose is None:
            skipped["pose"] += 1; continue
        T, F, orders = build(sc, origin, t, f, pose)
        for o in orders:
            o["cc"] = {}
            o["lc"] = run(o["clean"], o["pos"], o["ids"], cache=o["cc"])
            o["lx"] = run(o["corrupt"], o["pos"], o["ids"])
        clean_ld, corrupt_ld = sum(o["lc"] for o in orders), sum(o["lx"] for o in orders)
        if not args.all_pairs and not (clean_ld > 0 > corrupt_ld):
            skipped["filter"] += 1; continue
        gap = clean_ld - corrupt_ld
        if abs(gap) < args.min_gap:
            skipped["gap"] += 1; continue
        grid, all_heads = {}, {}
        for L in ([] if args.eval_heads else layers):
            for h in range(H):
                pl = sum(run(o["corrupt"], o["pos"], o["ids"], src=o["cc"], heads={L: (h,)}) for o in orders)
                grid[f"{L}:{h}"] = (pl - corrupt_ld) / gap
            pl = sum(run(o["corrupt"], o["pos"], o["ids"], src=o["cc"], heads={L: tuple(range(H))}) for o in orders)
            all_heads[str(L)] = (pl - corrupt_ld) / gap
        rows.append({"pair": key, "scene": si, "origin": origin, "target_i": t, "foil_i": f, "target": T, "foil": F,
                     "hand": sc.hand, "ld_clean": clean_ld, "ld_corrupt": corrupt_ld, "grid": grid,
                     "all_heads": all_heads})
        done.add(key); n_new += 1
        if args.save_every and n_new % args.save_every == 0:
            save()
    save()
    if not rows:
        print("no pairs"); return
    if args.eval_heads:  # held-out: the head set was chosen on other pairs
        by_head = {}
        top = [x.strip() for x in args.eval_heads.split(",") if x.strip()]
        rank = top + [f"{L}:{h}" for L in layers for h in range(H) if f"{L}:{h}" not in top]
    else:
        by_head = {f"{L}:{h}": [r["grid"][f"{L}:{h}"] for r in rows] for L in layers for h in range(H)}
        rank = sorted(by_head, key=lambda x: np.median(by_head[x]), reverse=True)
        top = rank[:args.top_k]
    rr = random.Random(args.seed)
    matched = []
    for x in top:  # a random non-top head from the same layer as each top head
        L = x.split(":")[0]
        matched.append(f"{L}:{rr.choice([h for h in range(H) if f'{L}:{h}' not in top and f'{L}:{h}' not in matched])}")
    anyrand = rr.sample([x for x in rank if x not in top], len(top))
    sets = {"top": top, "matched_random": matched, "any_random": anyrand}
    summary = {"heads": {x: stats(v) for x, v in by_head.items()}, "ranking": rank[:50],
               "layers_all_heads": {} if args.eval_heads else
               {str(L): stats([r["all_heads"][str(L)] for r in rows]) for L in layers},
               "sets": sets, "held_out": bool(args.eval_heads)}

    def byL(hs):
        d = {}
        for x in hs:
            d.setdefault(int(x.split(":")[0]), []).append(int(x.split(":")[1]))
        return {L: tuple(v) for L, v in d.items()}
    # ---- joint sets, both directions (pairs are rebuilt; caches for both images)
    res = {k: {"restored": [], "induced": []} for k in sets}
    for r in tqdm(rows, desc="joint sets"):
        si, origin, t, f = r["scene"], r["origin"], r["target_i"], r["foil_i"]
        sc = G.make_scene(si, names, hands, args.kang_obj_dir, args.hand_dir, k=args.n_obj, seed=args.seed)
        pose = G.foil_side_pose(sc, t, f, args.kang_obj_dir, args.hand_dir)
        _, _, orders = build(sc, origin, t, f, pose)
        for o in orders:
            o["cc"], o["xc"] = {}, {}
            run(o["clean"], o["pos"], o["ids"], cache=o["cc"]); run(o["corrupt"], o["pos"], o["ids"], cache=o["xc"])
        gap = r["ld_clean"] - r["ld_corrupt"]
        for k, hs in sets.items():
            hl = byL(hs)
            pl = sum(run(o["corrupt"], o["pos"], o["ids"], src=o["cc"], heads=hl) for o in orders)
            pc = sum(run(o["clean"], o["pos"], o["ids"], src=o["xc"], heads=hl) for o in orders)
            res[k]["restored"].append((pl - r["ld_corrupt"]) / gap)
            res[k]["induced"].append((r["ld_clean"] - pc) / gap)
    summary["joint"] = {k: {d: stats(v) for d, v in x.items()} for k, x in res.items()}
    save(summary=summary)
    print(f"pairs={len(rows)} skipped={skipped}")
    print("layer  best-head  median   all-heads")
    for L in ([] if args.eval_heads else layers):
        b = max((f"{L}:{h}" for h in range(H)), key=lambda x: np.median(by_head[x]))
        print(f"L{L:2d}  {b:>6s}  {np.median(by_head[b]):7.3f}  {summary['layers_all_heads'][str(L)]['median']:7.3f}")
    print("top:", ", ".join(top))
    for k in sets:
        print(f"  {k:15s} restored {summary['joint'][k]['restored']['median']}  induced {summary['joint'][k]['induced']['median']}")
    for h in handles:
        h.remove()
    if args.no_attention:
        save(final=True, summary=summary); return

    # ---- step B: attention of every head in `layers` from prefix / last token to TIP, TARGET, FOIL
    lm.config._attn_implementation = "eager"  # text layers only
    store = {}

    def ahook(L):
        def get(module, inp, out):
            w = out[1]
            assert w is not None, "attention weights not returned (eager not active)"
            store[L] = (w[0, :, store["q"], :].float() @ store["M"]).cpu()  # [H, nq, 3]
        return get
    ah = [lm.layers[L].self_attn.register_forward_hook(ahook(L)) for L in layers]
    acc = {}  # (head, cond, query, region) -> list
    for r in tqdm(rows, desc="attention"):
        si, origin, t, f = r["scene"], r["origin"], r["target_i"], r["foil_i"]
        sc = G.make_scene(si, names, hands, args.kang_obj_dir, args.hand_dir, k=args.n_obj, seed=args.seed)
        pose = G.foil_side_pose(sc, t, f, args.kang_obj_dir, args.hand_dir)
        T, F, orders = build(sc, origin, t, f, pose)
        tip = dict(zip(("clean", "corrupt"), tips(sc, origin, t, pose)))
        tbox = G.obj_box(args.kang_obj_dir, T, sc.objects[t][1]); fbox = G.obj_box(args.kang_obj_dir, F, sc.objects[f][1])
        for o in orders:
            for cond in ("clean", "corrupt"):
                enc = o[cond]
                regs = [_positions_from_pred(vlm, enc, lambda z: _disk_overlap(z, tip[cond], args.tip_radius)),
                        _positions_from_pred(vlm, enc, lambda z: _rect_overlap(z, tbox)),
                        _positions_from_pred(vlm, enc, lambda z: _rect_overlap(z, fbox))]
                M = torch.zeros(enc.seq_len, 3, device=vlm.device)
                for j, rg in enumerate(regs):
                    if len(rg):
                        M[rg.to(vlm.device), j] = 1.0
                store.clear(); store["q"] = _prefix_positions(vlm, enc, prefix).to(vlm.device); store["M"] = M
                with torch.no_grad():
                    vlm.model(**enc.inputs, use_cache=False, logits_to_keep=1, output_attentions=True)
                for L in layers:
                    a = store[L]  # [H, nq, 3]
                    for qn, qa in (("prefix", a.mean(1)), ("last", a[:, -1])):
                        for j, rn in enumerate(("TIP", "TARGET", "FOIL")):
                            for h in range(H):
                                acc.setdefault(f"{L}:{h}|{cond}|{qn}|{rn}", []).append(float(qa[h, j]))
    for h in ah:
        h.remove()
    summary["attention"] = {k: round(float(np.mean(v)), 5) for k, v in acc.items()}
    save(final=True, summary=summary)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
