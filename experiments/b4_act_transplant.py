"""B4 activation transplant: move the LoRA direction fix into the base residual stream.

Calibration compares a loaded LoRA with its disabled base on held-out training-style
scenes.  It averages the LoRA-minus-base residual at image positions in --img_layers
and text positions (after the image span) in --txt_layers.  Evaluation adds those
mean deltas to the frozen base, separately by route, and compares it with the full
LoRA ceiling and a norm-matched random-vector control.  Behaviour and optional
name-tag readouts are summed over both possible name orders.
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

from b4_finetune import add_lora, parse_layers  # noqa: E402
from deixis import gesture as G  # noqa: E402
from deixis.common import base_parser, load_vlm, out_dir, save_json  # noqa: E402


def _csv(s):
    return [x for x in s.split(",") if x]


def _load_lora(vlm, path):
    state = torch.load(path, weights_only=False)
    mods = add_lora(vlm.model.model.language_model, state["rank"], state["alpha"], layers=state.get("layers"))
    assert len(mods) == len(state["A"]), (len(mods), len(state["A"]))
    for m, A, B in zip(mods, state["A"], state["B"]):
        m.A.data.copy_(A.to(m.A.device))
        m.B.data.copy_(B.to(m.B.device))
    return mods


def _set_lora(mods, enabled):
    for m in mods:
        m.enabled = enabled
        m.mask = None


def _summary(rows):
    out = {}
    for cond in sorted({r["placement"] for r in rows}):
        for intervention in sorted({r["intervention"] for r in rows}):
            for alpha in sorted({r["alpha"] for r in rows}):
                sub = [r for r in rows if r["placement"] == cond and r["intervention"] == intervention
                       and r["alpha"] == alpha]
                if not sub:
                    continue
                ld = np.array([r["ld"] for r in sub])
                key = f"{cond}/{intervention}/alpha_{alpha:g}"
                s = {"n": len(sub), "acc": round(float((ld > 0).mean()), 4),
                     "median_ld": round(float(np.median(ld)), 4), "mean_ld": round(float(ld.mean()), 4)}
                for L in sorted(k for k in sub[0] if k.startswith("tag_L")):
                    x = np.array([r[L] for r in sub])
                    s[f"{L}_acc"] = round(float((x > 0).mean()), 4)
                    s[f"{L}_mean"] = round(float(x.mean()), 4)
                out[key] = s
    return out


def main():
    p = base_parser(__doc__)
    p.add_argument("--kang_obj_dir", required=True)
    p.add_argument("--hand_dir", required=True)
    p.add_argument("--exclude_hands", default="")
    p.add_argument("--lora", required=True)
    p.add_argument("--steer_dirs", default="", help="name_tag_dirs.pt; required unless --no_tag")
    p.add_argument("--no_tag", action="store_true", help="skip the name-tag readout")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--calib_start", type=int, default=300)
    p.add_argument("--calib_end", type=int, default=340)
    p.add_argument("--scene_start", type=int, default=100)
    p.add_argument("--scene_end", type=int, default=160)
    p.add_argument("--calib_cues", default="photo,cartoon")
    p.add_argument("--cues", default="photo")
    p.add_argument("--img_layers", default="12-17")
    p.add_argument("--txt_layers", default="18-21")
    p.add_argument("--tag_layers", default="20,22,24")
    p.add_argument("--alphas", default="1.0")
    p.add_argument("--wide", action="store_true", help="also evaluate foil_side_wide (170-px gap)")
    p.add_argument("--save_every", type=int, default=10)
    args = p.parse_args()
    if args.calib_end > args.scene_start and args.calib_start < args.scene_end:
        p.error("calibration and evaluation scene ranges must be disjoint")
    if not args.no_tag and not args.steer_dirs:
        p.error("--steer_dirs is required unless --no_tag")

    vlm = load_vlm(args)
    vlm.answer_aliases = {}
    img_layers = parse_layers(args.img_layers, vlm.n_layers)
    txt_layers = parse_layers(args.txt_layers, vlm.n_layers)
    tag_layers = [int(x) for x in _csv(args.tag_layers)]
    alphas = [float(x) for x in _csv(args.alphas)]
    calib_cues, cues = _csv(args.calib_cues), _csv(args.cues)
    od = out_dir(args, "gesture_transplant")
    delta_path = os.path.join(od, "deltas.pt")
    mods = _load_lora(vlm, args.lora)
    print(f"loaded LoRA {args.lora}: {len(mods)} modules")

    with open(os.path.join(args.hand_dir, "hands.json")) as f:
        hands = [h for h in sorted(json.load(f)) if h not in set(_csv(args.exclude_hands))]
    names = G.pool(args.kang_obj_dir)
    first_tok = {n: vlm.tok.encode(" " + n, add_special_tokens=False)[0] for n in names}
    last_sub = {n: vlm.tok.tokenize(" " + n)[-1] for n in names}

    def ok_pair(a, b):
        return first_tok[a] != first_tok[b] and last_sub[a] != last_sub[b]

    # ---------------------------------------------------------------- calibration
    sums = {"img": {}, "txt": {}}
    counts = {"img": {}, "txt": {}}

    def collect(enc, route, layers, pos):
        if len(pos) == 0:
            return
        _set_lora(mods, False)
        _, base = vlm.run_cache(enc, pos, layers)
        _set_lora(mods, True)
        _, lora = vlm.run_cache(enc, pos, layers)
        for i, L in enumerate(layers):
            d = (lora[i] - base[i]).mean(0).float().cpu()
            sums[route][L] = sums[route].get(L, torch.zeros_like(d)) + d
            counts[route][L] = counts[route].get(L, 0) + 1

    for si in tqdm(range(args.calib_start, args.calib_end), desc="calibrate deltas"):
        sc = G.make_scene(si, names, hands, args.kang_obj_dir, args.hand_dir, k=args.k, seed=args.seed)
        near_sc = G.make_scene(si, names, hands, args.kang_obj_dir, args.hand_dir, k=args.k, seed=args.seed,
                               reaches=("far", "near"))
        rng = random.Random(f"{args.seed}-q-{si}")
        for origin, targets in sc.valid.items():
            for t in targets:
                f = G.foil_index(sc, t, origin, rng, ok_pair)
                rng.random()
                T, F = sc.objects[t][0], sc.objects[f][0]
                poses = {"far": None, "near": None,
                         "foil_side": G.foil_side_pose(sc, t, f, args.kang_obj_dir, args.hand_dir)}
                for placement, pose in poses.items():
                    if placement == "near" and t not in near_sc.valid.get(origin, []):
                        continue
                    if placement == "foil_side" and pose is None:
                        continue
                    for cue in calib_cues:
                        img = G.render(sc, origin, t, cue, args.kang_obj_dir, args.hand_dir,
                                       reach="near" if placement == "near" else None, pose=pose)
                        for a, b in ((T, F), (F, T)):
                            enc = vlm.encode(img, G.QUERY.format(cue=G.CUE_WORD[cue], first=a, second=b),
                                             prefix=G.PREFIX.format(cue=G.CUE_WORD[cue]))
                            collect(enc, "img", img_layers, enc.image_pos)
                            collect(enc, "txt", txt_layers, vlm.text_positions(enc))
    deltas = {route: {L: sums[route][L] / counts[route][L] for L in sums[route]} for route in sums}
    torch.save({"deltas": deltas, "counts": counts, "img_layers": img_layers, "txt_layers": txt_layers,
                "calib_cues": calib_cues, "model": vlm.model_id, "lora": args.lora}, delta_path)
    print("saved deltas:", delta_path, {r: counts[r] for r in counts})

    # The random control is deterministic, independent per layer, and matched to each delta's norm.
    rnd = {"img": {}, "txt": {}}
    gen = torch.Generator(device="cpu").manual_seed(args.seed + 401)
    for route, ds in deltas.items():
        for L, d in ds.items():
            v = torch.randn(d.shape, generator=gen, dtype=torch.float32)
            rnd[route][L] = v * (d.norm() / v.norm())

    W = {}
    if not args.no_tag:
        sd = torch.load(args.steer_dirs, weights_only=False)
        for cue in cues:
            W[cue] = {L: sd["dirs"][cue][sd["layers"].index(L)].float() for L in tag_layers}

    def additions(enc, intervention, alpha):
        source = rnd if intervention == "random" else deltas
        add = {}
        if intervention in ("img", "both", "random"):
            add.update({L: (enc.image_pos, alpha * source["img"][L]) for L in img_layers})
        if intervention in ("txt", "both", "random"):
            add.update({L: (vlm.text_positions(enc), alpha * source["txt"][L]) for L in txt_layers})
        return add

    # ---------------------------------------------------------------- evaluation
    placements = ["far", "foil_side"] + (["foil_side_wide"] if args.wide else [])
    rows_by_cue = {cue: [] for cue in cues}
    for si in tqdm(range(args.scene_start, args.scene_end), desc="evaluate transplant"):
        sc = G.make_scene(si, names, hands, args.kang_obj_dir, args.hand_dir, k=args.k, seed=args.seed)
        rng = random.Random(f"{args.seed}-q-{si}")
        for origin, targets in sc.valid.items():
            for t in targets:
                f = G.foil_index(sc, t, origin, rng, ok_pair)
                rng.random()
                T, F = sc.objects[t][0], sc.objects[f][0]
                poses = {"far": None,
                         "foil_side": G.foil_side_pose(sc, t, f, args.kang_obj_dir, args.hand_dir),
                         "foil_side_wide": G.foil_side_pose(sc, t, f, args.kang_obj_dir, args.hand_dir, gap=170.0)}
                for cue in cues:
                    for placement in placements:
                        if placement != "far" and poses[placement] is None:
                            continue
                        img = G.render(sc, origin, t, cue, args.kang_obj_dir, args.hand_dir, pose=poses[placement])
                        encs = [vlm.encode(img, G.QUERY.format(cue=G.CUE_WORD[cue], first=a, second=b),
                                           prefix=G.PREFIX.format(cue=G.CUE_WORD[cue]))
                                for a, b in ((T, F), (F, T))]
                        runs = [("none", 0.0), ("lora", 0.0)]
                        runs += [(x, alpha) for alpha in alphas for x in ("img", "txt", "both", "random")]
                        for intervention, alpha in runs:
                            _set_lora(mods, intervention == "lora")
                            ld, tags = 0.0, ({} if args.no_tag else {L: 0.0 for L in tag_layers})
                            for enc in encs:
                                add = None if intervention in ("none", "lora") else additions(enc, intervention, alpha)
                                if args.no_tag:
                                    logits = vlm.forward(enc, add=add)
                                else:
                                    px = torch.tensor([vlm.find_token(enc, T, 0), vlm.find_token(enc, F, 0)])
                                    logits, acts = vlm.run_cache(enc, px, tag_layers, add=add)
                                    for j, L in enumerate(tag_layers):
                                        tags[L] += float((acts[j, 0] - acts[j, 1]) @ W[cue][L])
                                lp = torch.log_softmax(logits.float(), -1)
                                ld += float(lp[first_tok[T]] - lp[first_tok[F]])
                            r = {"scene": si, "origin": origin, "hand": sc.hand, "target": T, "foil": F,
                                 "placement": placement, "intervention": intervention, "alpha": alpha,
                                 "ld": round(ld, 4), "acc": ld > 0}
                            r.update({f"tag_L{L}": round(v, 4) for L, v in tags.items()})
                            rows_by_cue[cue].append(r)
        if args.save_every and (si - args.scene_start + 1) % args.save_every == 0:
            for cue, rows in rows_by_cue.items():
                save_json({"rows": rows}, os.path.join(od, f"{cue}.json"))

    for cue, rows in rows_by_cue.items():
        summary = _summary(rows)
        path = os.path.join(od, f"{cue}.json")
        save_json({"rows": rows, "summary": summary, "cue": cue, "model": vlm.model_id,
                   "img_layers": img_layers, "txt_layers": txt_layers, "tag_layers": tag_layers,
                   "deltas": delta_path}, path)
        print(f"{cue}: n={len(rows)}")
        for key, value in summary.items():
            print(f"  {key:38s} {value}")


if __name__ == "__main__":
    main()
