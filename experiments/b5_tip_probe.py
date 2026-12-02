"""B5 step D: what do the fingertip / hand image tokens encode, layer by layer?

For each far (CLEAN) / foil-side (CORRUPT) pair (no behaviour filter), one forward per image. Pre-hooks on every text
decoder layer record, at resid_pre (L0 = the vision encoder's output as the LLM receives it), the mean vector of:
  TIP   fingertip-disc tokens that do NOT overlap any object box dilated by --obj_margin (no object pixels)
  HAND  cue-pixel tokens
  OBJ_i each object's box tokens that do not overlap the cue
and the mean over all image tokens (used for centring).

Tests, per layer:
  1. Neighbour retrieval (label-free): with centred vectors, which of the scene's objects is the TIP mean most similar
     to (cosine)? Rates of retrieving (a) the object nearest the fingertip and (b) the pointed-at target. Chance = 1/n_obj.
     In CORRUPT images (a) is the foil and (b) the target. In CLEAN images (a) is the nearest object to the far tip.
  2. Offset decoding (ridge, 2-fold split by scene): from the TIP (or HAND) mean in CORRUPT images, decode the (dx, dy)
     from the fingertip to (a) the nearest object and (b) the pointed target. Report R^2 for each.
  3. Direction decoding: from the HAND mean, decode (cos, sin) of the pointing direction, both images.
If (1a) or (2a) is high already at L0, the neighbour's identity or position is mixed into the fingertip tokens by the
vision encoder; if (2b) or (3) is high, the ray information is present too.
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

from b3_region_patch import _disk_overlap, _load_lora, _positions_from_pred, _rect_mask_overlap, _rect_overlap
from b5_head_patch import tips
from deixis import gesture as G
from deixis.common import base_parser, load_vlm, out_dir, save_json


def ridge_cv(X, Y, groups, alphas=(1e0, 1e1, 1e2, 1e3, 1e4, 1e5)):
    """R^2 on held-out scenes (2 folds by scene parity); alpha chosen inside each training fold (2-fold)."""
    X = np.asarray(X, np.float64); Y = np.asarray(Y, np.float64); g = np.asarray(groups)

    def fit_pred(Xa, Ya, Xb, a):
        mu, sd = Xa.mean(0), Xa.std(0) + 1e-6; ym = Ya.mean(0)
        A, B = (Xa - mu) / sd, (Xb - mu) / sd
        # dual form: n << d
        K = A @ A.T
        W = A.T @ np.linalg.solve(K + a * np.eye(len(A)), Ya - ym)
        return B @ W + ym

    def r2(y, yh):
        return 1 - ((y - yh) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()
    preds = np.zeros_like(Y)
    for fold in (0, 1):
        tr, te = (g % 2) != fold, (g % 2) == fold
        if tr.sum() < 10 or te.sum() < 5:
            return None
        inner = g[tr] % 4 < 2
        best = max(alphas, key=lambda a: r2(Y[tr][~inner], fit_pred(X[tr][inner], Y[tr][inner], X[tr][~inner], a)))
        preds[te] = fit_pred(X[tr], Y[tr], X[te], best)
    return round(float(r2(Y, preds)), 4)


def main():
    p = base_parser(__doc__)
    p.add_argument("--kang_obj_dir", required=True)
    p.add_argument("--hand_dir", required=True)
    p.add_argument("--exclude_hands", default="")
    p.add_argument("--cue", default="photo", choices=["photo", "cartoon", "arrow"])
    p.add_argument("--scene_start", type=int, default=100)
    p.add_argument("--scene_end", type=int, default=300)
    p.add_argument("--max_pairs", type=int, default=400)
    p.add_argument("--n_obj", type=int, default=5)
    p.add_argument("--tip_radius", type=float, default=64.0)
    p.add_argument("--obj_margin", type=float, default=16.0, help="px dilation of object boxes excluded from TIP")
    p.add_argument("--lora", default="")
    p.add_argument("--out_tag", default="")
    args = p.parse_args()
    vlm = load_vlm(args)
    if args.lora:
        print(f"loaded LoRA {args.lora}: {len(_load_lora(vlm, args.lora))} modules")
    lm = vlm.model.model.language_model
    NL = vlm.n_layers
    state = {"groups": None, "img": None, "out": None}

    def make(L):
        def pre(module, a, kw):
            if state["groups"] is None:
                return None
            hs = a[0] if a else kw["hidden_states"]
            x = hs[0].float()
            state["out"]["_img"][L] = x[state["img"]].mean(0).cpu()
            for name, pos in state["groups"].items():
                if len(pos):
                    state["out"][name][L] = x[pos].mean(0).cpu()
            return None
        return pre
    handles = [lm.layers[L].register_forward_pre_hook(make(L), with_kwargs=True) for L in range(NL)]

    def collect(enc, groups):
        state["groups"] = {k: v.to(vlm.device) for k, v in groups.items()}
        state["img"] = enc.image_pos.to(vlm.device)
        state["out"] = {k: [None] * NL for k in list(groups) + ["_img"]}
        try:
            with torch.no_grad():
                vlm.model(**enc.inputs, use_cache=False, logits_to_keep=1)
        finally:
            out = state["out"]; state.update(groups=None, img=None, out=None)
        return {k: (torch.stack(v) if all(t is not None for t in v) else None) for k, v in out.items()}

    with open(os.path.join(args.hand_dir, "hands.json")) as f:
        hands = [x for x in sorted(json.load(f)) if x not in set(filter(None, args.exclude_hands.split(",")))]
    names = G.pool(args.kang_obj_dir)
    first = {n: vlm.tok.encode(" " + n, add_special_tokens=False)[0] for n in names}
    last = {n: vlm.tok.tokenize(" " + n)[-1] for n in names}
    ok = lambda a, b: first[a] != first[b] and last[a] != last[b]
    q = G.QUERY.format(cue=G.CUE_WORD[args.cue], first="A", second="B")  # image tokens precede the text (causal)

    def box_dist(pt, bx):
        return math.hypot(max(bx[0] - pt[0], 0, pt[0] - bx[2]), max(bx[1] - pt[1], 0, pt[1] - bx[3]))

    recs, n = [], 0
    for si in tqdm(range(args.scene_start, args.scene_end), desc="tip probe"):
        if n >= args.max_pairs:
            break
        sc = G.make_scene(si, names, hands, args.kang_obj_dir, args.hand_dir, k=args.n_obj, seed=args.seed)
        rng = random.Random(f"{args.seed}-q-{si}")
        boxes = [G.obj_box(args.kang_obj_dir, nm, c) for nm, c in sc.objects]
        dil = [(b[0] - args.obj_margin, b[1] - args.obj_margin, b[2] + args.obj_margin, b[3] + args.obj_margin) for b in boxes]
        for origin, targets in sc.valid.items():
            for t in targets:
                if n >= args.max_pairs:
                    break
                f = G.foil_index(sc, t, origin, rng, ok); rng.random()
                pose = G.foil_side_pose(sc, t, f, args.kang_obj_dir, args.hand_dir)
                if pose is None:
                    continue
                tc = G.cell_center(sc.objects[t][1]); base = G.cue_base(G.ORIGINS[origin], tc)
                tip = dict(zip(("clean", "corrupt"), tips(sc, origin, t, pose)))
                geo = {"clean": (base, tc), "corrupt": (pose[0], pose[1])}
                rec = {"scene": si, "origin": origin, "t": t, "f": f}
                for cond in ("clean", "corrupt"):
                    img = G.render(sc, origin, t, args.cue, args.kang_obj_dir, args.hand_dir,
                                   pose=None if cond == "clean" else pose)
                    enc = vlm.encode(img, q)
                    mask = G.cue_mask(args.cue, geo[cond][0], geo[cond][1], sc.hand, args.hand_dir)
                    groups = {"TIP": _positions_from_pred(vlm, enc, lambda z: _disk_overlap(z, tip[cond], args.tip_radius)
                                                          and not any(_rect_overlap(z, d) for d in dil)),
                              "HAND": _positions_from_pred(vlm, enc, lambda z: _rect_mask_overlap(mask, *z))}
                    for i, bx in enumerate(boxes):
                        groups[f"OBJ{i}"] = _positions_from_pred(vlm, enc, lambda z, bx=bx: _rect_overlap(z, bx)
                                                                 and not _rect_mask_overlap(mask, *z))
                    if not len(groups["TIP"]):
                        rec = None; break
                    feats = collect(enc, groups)
                    near = min(range(len(boxes)), key=lambda i: box_dist(tip[cond], boxes[i]))
                    (bx0, by0), (tx0, ty0) = geo[cond]
                    ang = math.atan2(ty0 - by0, tx0 - bx0)
                    rec[cond] = {"feats": {k: (v.half().numpy() if v is not None else None) for k, v in feats.items()},
                                 "near": near, "target": t, "n_tip": int(len(groups["TIP"])),
                                 "near_xy": G.cell_center(sc.objects[near][1]), "target_xy": tc, "tip_xy": tip[cond],
                                 "dir": (math.cos(ang), math.sin(ang))}
                if rec is None:
                    continue
                recs.append(rec); n += 1
    for h in handles:
        h.remove()
    print(f"pairs={len(recs)}")
    out = {"cue": args.cue, "model": vlm.model_id, "n_pairs": len(recs), "n_obj": args.n_obj,
           "tip_radius": args.tip_radius, "obj_margin": args.obj_margin, "layers": list(range(NL)),
           "corrupt_near_is_foil": float(np.mean([r["corrupt"]["near"] == r["f"] for r in recs])) if recs else None,
           "clean_near_is_target": float(np.mean([r["clean"]["near"] == r["t"] for r in recs])) if recs else None,
           "retrieval": {}, "decode": {}}
    groups = np.array([r["scene"] for r in recs])
    for cond in ("clean", "corrupt"):
        ret = {"nearest": [], "target": []}
        for L in range(NL):
            hit_n, hit_t = [], []
            for r in recs:
                fe = r[cond]["feats"]; c = fe["_img"][L].astype(np.float32)
                tipv = fe["TIP"][L].astype(np.float32) - c
                sims = []
                for i in range(args.n_obj):
                    o = fe.get(f"OBJ{i}")
                    if o is None:
                        sims.append(-np.inf); continue
                    ov = o[L].astype(np.float32) - c
                    sims.append(float(tipv @ ov / (np.linalg.norm(tipv) * np.linalg.norm(ov) + 1e-8)))
                best = int(np.argmax(sims))
                hit_n.append(best == r[cond]["near"]); hit_t.append(best == r[cond]["target"])
            ret["nearest"].append(round(float(np.mean(hit_n)), 4)); ret["target"].append(round(float(np.mean(hit_t)), 4))
        out["retrieval"][cond] = ret
    for src in ("TIP", "HAND"):
        dec = {"nearest_xy": [], "target_xy": [], "direction": []}
        for L in range(NL):
            Xc = np.stack([r["corrupt"]["feats"][src][L].astype(np.float32) - r["corrupt"]["feats"]["_img"][L] for r in recs])
            # offsets from the fingertip, so the tokens' own position cannot explain the decoding
            off = lambda r, k: (r["corrupt"][k][0] - r["corrupt"]["tip_xy"][0], r["corrupt"][k][1] - r["corrupt"]["tip_xy"][1])
            dec["nearest_xy"].append(ridge_cv(Xc, [off(r, "near_xy") for r in recs], groups))
            dec["target_xy"].append(ridge_cv(Xc, [off(r, "target_xy") for r in recs], groups))
            Xb = np.concatenate([Xc, np.stack([r["clean"]["feats"][src][L].astype(np.float32) - r["clean"]["feats"]["_img"][L]
                                                for r in recs])])
            Yb = [r["corrupt"]["dir"] for r in recs] + [r["clean"]["dir"] for r in recs]
            dec["direction"].append(ridge_cv(Xb, Yb, np.concatenate([groups, groups])))
        out["decode"][src] = dec
    # position-only control: the same targets decoded from a cubic polynomial of the fingertip's (x, y) alone. If this
    # matches the TIP/HAND R2, the token decoding says nothing beyond where the fingertip is.
    def geo(xy):
        x, y = xy[0] / 1000.0, xy[1] / 1000.0
        return [x, y, x * x, y * y, x * y, x ** 3, y ** 3, x * x * y, x * y * y]
    small = (1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1)
    try:
        Gc = [geo(r["corrupt"]["tip_xy"]) for r in recs]
        off = lambda r, k: (r["corrupt"][k][0] - r["corrupt"]["tip_xy"][0], r["corrupt"][k][1] - r["corrupt"]["tip_xy"][1])
        out["decode"]["GEO_tip_xy"] = {
            "nearest_xy": ridge_cv(Gc, [off(r, "near_xy") for r in recs], groups, small),
            "target_xy": ridge_cv(Gc, [off(r, "target_xy") for r in recs], groups, small),
            "direction": ridge_cv(Gc + [geo(r["clean"]["tip_xy"]) for r in recs],
                                  [r["corrupt"]["dir"] for r in recs] + [r["clean"]["dir"] for r in recs],
                                  np.concatenate([groups, groups]), small)}
    except Exception as e:  # never lose the main results to the control
        print(f"position-only control failed: {e!r}")
        out["decode"]["GEO_tip_xy"] = {"nearest_xy": None, "target_xy": None, "direction": None}
    od = out_dir(args, "gesture_tipprobe"); path = os.path.join(od, f"{args.cue}{args.out_tag}.json")
    save_json(out, path)
    print(f"near-is-foil (corrupt) {out['corrupt_near_is_foil']}  near-is-target (clean) {out['clean_near_is_target']}")
    print("layer  retr corrupt near/target  retr clean near/target  TIP R2 near/target  HAND dir R2")
    for L in range(0, NL, 2):
        rc, rl, d = out["retrieval"]["corrupt"], out["retrieval"]["clean"], out["decode"]
        print(f"L{L:2d}   {rc['nearest'][L]:.3f} / {rc['target'][L]:.3f}          {rl['nearest'][L]:.3f} / {rl['target'][L]:.3f}"
              f"          {d['TIP']['nearest_xy'][L]} / {d['TIP']['target_xy'][L]}      {d['HAND']['direction'][L]}")
    g = out["decode"]["GEO_tip_xy"]
    print(f"position-only control (tip x,y cubic): near {g['nearest_xy']}  target {g['target_xy']}  dir {g['direction']}")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
