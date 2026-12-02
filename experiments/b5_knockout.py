"""B5 step C: attention knockout on far (CLEAN) / foil-side (CORRUPT) pairs.

Blocks attention from a set of query positions to a set of key positions in a window of text-decoder layers, then
measures the order-balanced LD = logP(target) - logP(foil). Pairs and filter are those of b3_region_patch / b5_head_patch.

Per condition and pair:
  fixed   = (LD_corrupt_ko - LD_corrupt) / (LD_clean - LD_corrupt)   share of the proximity error removed
  damage  = (LD_clean - LD_clean_ko)     / (LD_clean - LD_corrupt)   harm to the correct far answer
Query sets: text (every token after the image), question (text minus the forced prefix), prefix (forced answer
prefix incl. the last token), last (final token). Key sets, from each image's own geometry: TIP (disc around the
fingertip), HAND (cue pixels), FOIL / TARGET (object boxes), RANDOM (background tokens, size-matched to TIP), IMAGE.
Implementation: the text layers' SDPA attention function is wrapped; every text layer (baseline included) uses an explicit causal mask, and in an active layer that mask also has
the blocked (query, key) entries. The vision tower is untouched.
"""
import hashlib
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn.functional as Fn
from tqdm import tqdm

from b3_region_patch import _disk_overlap, _load_lora, _positions_from_pred, _prefix_positions, _rect_mask_overlap, _rect_overlap
from b5_head_patch import stats, tips
from deixis import gesture as G
from deixis.common import base_parser, load_vlm, out_dir, save_json

WINDOWS = {"0-5": range(0, 6), "6-11": range(6, 12), "12-17": range(12, 18), "18-23": range(18, 24),
           "24-29": range(24, 30), "30-35": range(30, 36), "0-35": range(0, 36)}
MAIN_Q, MAIN_K = ("text", "last"), ("TIP", "HAND", "FOIL", "TARGET", "RANDOM", "IMAGE")
EXTRA_Q, EXTRA_K = ("question", "prefix"), ("TIP", "IMAGE")
FOCUS_K = ("TIP", "TIPHAND", "TIPBIG", "RANDOMBIG", "IMAGE")


def install_knockout(vlm):
    """Wrap the text decoder's attention function. Returns the shared state dict."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    lm = vlm.model.model.language_model
    impl = lm.config._attn_implementation
    if impl == "eager":
        lm.config._attn_implementation = impl = "sdpa"
    orig = ALL_ATTENTION_FUNCTIONS[impl]
    text_ids = {id(layer.self_attn): i for i, layer in enumerate(lm.layers)}
    st = {"layers": set(), "q": None, "k": None, "hits": 0}

    def wrapped(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kw):
        # Every text layer goes through the same explicit-mask SDPA path, knockout or not, so baselines and knockouts
        # share one kernel (switching kernels alone moves LD by ~0.25 in bf16). Blocking only happens in active layers.
        L = text_ids.get(id(module))
        if L is None:
            return orig(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling,
                        is_causal=is_causal, **kw)
        b, _, s, _ = query.shape
        sk = key.shape[2]
        assert b == 1 and s == sk, "knockout supports a single prefill pass only"
        neg = torch.finfo(query.dtype).min
        mask = torch.full((s, sk), neg, dtype=query.dtype, device=query.device).triu(1)
        if L in st["layers"] and st["q"] is not None and st["k"] is not None and len(st["k"]):
            qi, ki = st["q"].to(query.device), st["k"].to(query.device)
            mask[qi[:, None], ki[None, :]] = neg
        out = Fn.scaled_dot_product_attention(query, key, value, attn_mask=mask[None, None], dropout_p=0.0,
                                              scale=scaling, enable_gqa=query.shape[1] != key.shape[1])
        st["hits"] += 1
        return out.transpose(1, 2).contiguous(), None
    ALL_ATTENTION_FUNCTIONS[impl] = wrapped
    st.update(orig=orig, wrapped=wrapped)
    global ALL_ATTN, ATTN_IMPL
    ALL_ATTN, ATTN_IMPL = ALL_ATTENTION_FUNCTIONS, impl
    return st


def main():
    p = base_parser(__doc__)
    p.add_argument("--kang_obj_dir", required=True)
    p.add_argument("--hand_dir", required=True)
    p.add_argument("--exclude_hands", default="")
    p.add_argument("--cue", default="photo", choices=["photo", "cartoon", "arrow"])
    p.add_argument("--scene_start", type=int, default=100)
    p.add_argument("--scene_end", type=int, default=200)
    p.add_argument("--max_pairs", type=int, default=80)
    p.add_argument("--all_pairs", action="store_true")
    p.add_argument("--min_gap", type=float, default=1.0)
    p.add_argument("--n_obj", type=int, default=5)
    p.add_argument("--tip_radius", type=float, default=64.0)
    p.add_argument("--lora", default="")
    p.add_argument("--out_tag", default="")
    p.add_argument("--save_every", type=int, default=5)
    p.add_argument("--focus", action="store_true", help="text queries only, keys TIP / TIPHAND (tip disc + cue pixels) / "
                   "TIPBIG (disc of 2x radius) / RANDOMBIG (background, size-matched to TIPHAND) / IMAGE")
    args = p.parse_args()
    vlm = load_vlm(args); vlm.answer_aliases = {}
    if args.lora:
        print(f"loaded LoRA {args.lora}: {len(_load_lora(vlm, args.lora))} modules")
    if vlm.n_layers != 36:  # rescale the 36-layer windows proportionally (e.g. 28-layer 2B / 7B)
        sc36 = vlm.n_layers / 36
        for w, r in list(WINDOWS.items()):
            WINDOWS[w] = range(round(r.start * sc36), round(r.stop * sc36))
        print("rescaled windows:", {w: (r.start, r.stop - 1) for w, r in WINDOWS.items()})
    st = install_knockout(vlm)
    od = out_dir(args, "gesture_knockout"); path = os.path.join(od, f"{args.cue}{args.out_tag}.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    rows, skipped = old.get("rows", []), old.get("skipped", {"gap": 0, "filter": 0, "pose": 0})
    done = {r["pair"] for r in rows}
    with open(os.path.join(args.hand_dir, "hands.json")) as f:
        hands = [x for x in sorted(json.load(f)) if x not in set(filter(None, args.exclude_hands.split(",")))]
    names = G.pool(args.kang_obj_dir)
    first = {n: vlm.tok.encode(" " + n, add_special_tokens=False)[0] for n in names}
    last = {n: vlm.tok.tokenize(" " + n)[-1] for n in names}
    ok = lambda a, b: first[a] != first[b] and last[a] != last[b]
    cw = G.CUE_WORD[args.cue]; prefix = G.PREFIX.format(cue=cw)
    groups = ([("text", FOCUS_K)] if args.focus else
              [(q, MAIN_K) for q in MAIN_Q] + [(q, EXTRA_K) for q in EXTRA_Q])
    conds = [(q, k, w) for q, ks in groups for k in ks for w in WINDOWS]

    def ld(enc, ids, layers=(), q=None, k=None):
        st.update(layers=set(layers), q=q, k=k)
        try:
            z = torch.log_softmax(vlm.forward(enc).float(), -1)
        finally:
            st.update(layers=set(), q=None, k=None)
        return float(z[ids[0]] - z[ids[1]])

    def save(final=False, summary=None):
        save_json({"rows": rows, "summary": summary, "skipped": skipped, "cue": args.cue, "model": vlm.model_id,
                   "windows": list(WINDOWS), "tip_radius": args.tip_radius, "all_pairs": args.all_pairs,
                   "final": final}, path)

    n_new, checked = len(rows), False
    for si in tqdm(range(args.scene_start, args.scene_end), desc="knockout"):
        if args.max_pairs and n_new >= args.max_pairs:
            break
        sc = G.make_scene(si, names, hands, args.kang_obj_dir, args.hand_dir, k=args.n_obj, seed=args.seed)
        rng = random.Random(f"{args.seed}-q-{si}")
        for origin, targets in sc.valid.items():
            for t in targets:
                if args.max_pairs and n_new >= args.max_pairs:
                    break
                f = G.foil_index(sc, t, origin, rng, ok); rng.random()
                key = f"{si}:{origin}:{t}:{f}"
                if key in done:
                    continue
                pose = G.foil_side_pose(sc, t, f, args.kang_obj_dir, args.hand_dir)
                if pose is None:
                    skipped["pose"] += 1; continue
                T, F = sc.objects[t][0], sc.objects[f][0]
                imgs = {"clean": G.render(sc, origin, t, args.cue, args.kang_obj_dir, args.hand_dir),
                        "corrupt": G.render(sc, origin, t, args.cue, args.kang_obj_dir, args.hand_dir, pose=pose)}
                tc = G.cell_center(sc.objects[t][1])
                masks = {"clean": G.cue_mask(args.cue, G.cue_base(G.ORIGINS[origin], tc), tc, sc.hand, args.hand_dir),
                         "corrupt": G.cue_mask(args.cue, pose[0], pose[1], sc.hand, args.hand_dir)}
                tip = dict(zip(("clean", "corrupt"), tips(sc, origin, t, pose)))
                tbox = G.obj_box(args.kang_obj_dir, T, sc.objects[t][1]); fbox = G.obj_box(args.kang_obj_dir, F, sc.objects[f][1])
                boxes = [G.obj_box(args.kang_obj_dir, n, c) for n, c in sc.objects]
                orders = []
                for a, b in ((T, F), (F, T)):
                    qtext = G.QUERY.format(cue=cw, first=a, second=b)
                    o = {"ids": (first[T], first[F])}
                    for cond in ("clean", "corrupt"):
                        enc = vlm.encode(imgs[cond], qtext, prefix=prefix)
                        text = vlm.text_positions(enc); pre = _prefix_positions(vlm, enc, prefix)
                        qsets = {"text": text, "prefix": pre, "last": torch.tensor([enc.seq_len - 1]),
                                 "question": torch.tensor([i for i in text.tolist() if i not in set(pre.tolist())])}
                        tipk = _positions_from_pred(vlm, enc, lambda z: _disk_overlap(z, tip[cond], args.tip_radius))
                        bg = _positions_from_pred(vlm, enc, lambda z: not _rect_mask_overlap(masks[cond], *z)
                                                  and not any(_rect_overlap(z, bx) for bx in boxes)
                                                  and not _disk_overlap(z, tip[cond], args.tip_radius))
                        gen = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(
                            f"{args.seed}-{key}-{cond}-{a}".encode()).digest()[:8], "little") % (2 ** 63 - 1))
                        ksets = {"TIP": tipk,
                                 "HAND": _positions_from_pred(vlm, enc, lambda z: _rect_mask_overlap(masks[cond], *z)),
                                 "FOIL": _positions_from_pred(vlm, enc, lambda z: _rect_overlap(z, fbox)),
                                 "TARGET": _positions_from_pred(vlm, enc, lambda z: _rect_overlap(z, tbox)),
                                 "RANDOM": bg[torch.randperm(len(bg), generator=gen)[:len(tipk)]],
                                 "IMAGE": enc.image_pos.clone()}
                        if args.focus:
                            ksets["TIPHAND"] = torch.unique(torch.cat([tipk, ksets["HAND"]]))
                            ksets["TIPBIG"] = _positions_from_pred(
                                vlm, enc, lambda z: _disk_overlap(z, tip[cond], 2 * args.tip_radius))
                            bg2 = _positions_from_pred(vlm, enc, lambda z: not _rect_mask_overlap(masks[cond], *z)
                                                       and not any(_rect_overlap(z, bx) for bx in boxes)
                                                       and not _disk_overlap(z, tip[cond], 2 * args.tip_radius))
                            ksets["RANDOMBIG"] = bg2[torch.randperm(len(bg2), generator=gen)[:len(ksets["TIPHAND"])]]
                        o[cond] = (enc, qsets, ksets)
                    orders.append(o)
                base = {c: sum(ld(o[c][0], o["ids"]) for o in orders) for c in ("clean", "corrupt")}
                if not args.all_pairs and not (base["clean"] > 0 > base["corrupt"]):
                    skipped["filter"] += 1; continue
                gap = base["clean"] - base["corrupt"]
                if abs(gap) < args.min_gap:
                    skipped["gap"] += 1; continue
                if not checked:  # the wrapper must actually fire
                    h0 = st["hits"]; ld(orders[0]["corrupt"][0], orders[0]["ids"], WINDOWS["0-35"],
                                        orders[0]["corrupt"][1]["last"], orders[0]["corrupt"][2]["IMAGE"])
                    assert st["hits"] - h0 == vlm.n_layers, f"knockout wrapper fired {st['hits'] - h0} times"
                    # an active window with nothing blocked must equal the baseline exactly (same kernel everywhere)
                    o0 = orders[0]
                    same = ld(o0["corrupt"][0], o0["ids"], WINDOWS["0-35"], o0["corrupt"][1]["last"],
                              torch.zeros(0, dtype=torch.long))
                    plain = ld(o0["corrupt"][0], o0["ids"])
                    assert abs(same - plain) < 1e-3, f"empty knockout differs from baseline: {same} vs {plain}"
                    # and the explicit-mask path must stay close to the model's own kernel (bf16 rounding only)
                    ALL_ATTN[ATTN_IMPL] = st["orig"]
                    try:
                        native = ld(o0["corrupt"][0], o0["ids"])
                    finally:
                        ALL_ATTN[ATTN_IMPL] = st["wrapped"]
                    assert abs(plain - native) < max(0.5, 0.1 * abs(gap)), \
                        f"explicit-mask path far from native kernel: {plain} vs {native}"
                    print(f"knockout self-check ok: empty {same:.3f} = base {plain:.3f}; native kernel {native:.3f}")
                    checked = True
                res = {}
                for q, k, w in conds:
                    vals = {}
                    for c in ("clean", "corrupt"):
                        vals[c] = sum(ld(o[c][0], o["ids"], WINDOWS[w], o[c][1][q], o[c][2][k]) for o in orders)
                    res[f"{q}|{k}|{w}"] = {"fixed": (vals["corrupt"] - base["corrupt"]) / gap,
                                           "damage": (base["clean"] - vals["clean"]) / gap,
                                           "acc_corrupt": float(vals["corrupt"] > 0), "acc_clean": float(vals["clean"] > 0)}
                rows.append({"pair": key, "scene": si, "origin": origin, "target": T, "foil": F, "hand": sc.hand,
                             "ld_clean": base["clean"], "ld_corrupt": base["corrupt"],
                             "n_tip": int(len(orders[0]["corrupt"][2]["TIP"])),
                             "n_keys": {k: int(len(v)) for k, v in orders[0]["corrupt"][2].items()}, "res": res})
                done.add(key); n_new += 1
                if args.save_every and n_new % args.save_every == 0:
                    save()
    summary = {}
    for q, k, w in conds:
        c = f"{q}|{k}|{w}"
        summary[c] = {m: stats([r["res"][c][m] for r in rows]) for m in ("fixed", "damage")}
        summary[c]["acc_corrupt"] = round(float(np.mean([r["res"][c]["acc_corrupt"] for r in rows])), 4) if rows else None
        summary[c]["acc_clean"] = round(float(np.mean([r["res"][c]["acc_clean"] for r in rows])), 4) if rows else None
    save(final=True, summary=summary)
    print(f"pairs={len(rows)} skipped={skipped}")
    print("query|key        " + "  ".join(f"{w:>11s}" for w in WINDOWS) + "   (median fixed / damage)")
    for q, ks in groups:
        for k in ks:
            cells = [f"{summary[f'{q}|{k}|{w}']['fixed']['median']}/{summary[f'{q}|{k}|{w}']['damage']['median']}"
                     for w in WINDOWS]
            print(f"{q:8s}|{k:7s} " + "  ".join(f"{c:>11s}" for c in cells))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
